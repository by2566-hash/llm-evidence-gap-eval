"""No network. Exact reasoning fixtures, then whole-run tests using a scripted provider."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from itertools import product

import study_logic as s
from logic import Need, Observation, Slot, Plan, State, Step, evaluate, combine, leaf
from src.contracts import canonical
from measure import assess


def fact(name, entity, relation, unit, scope, case, idx=None, value=None, **changes):
    target = Slot(entity=entity, relation=relation, scope=scope, unit=unit)
    obs = []
    if idx:
        ref = case.sentences[idx - 1]
        obs.append(
            Observation(
                fact=target.model_copy(update=changes),
                span=ref.id,
                quote=ref.text,
                value=value,
            )
        )
    return Need(name=name, target=target, observations=obs)


def step(name, op, *inputs, rule=False):
    return Step(name=name, op=op, inputs=inputs, rule_spans=("P1.S1",) if rule else ())


def plan(needs, steps, yes="Yes", no="No", draft=None):
    return Plan(
        needs=needs,
        steps=steps,
        root=(steps or needs)[-1].name,
        true_answer=yes,
        false_answer=no,
        draft_answer=draft,
    )


def rate(case):
    a = fact("a", "Vale", "cartons", "carton", "dawn", case, 1, "72")
    b = fact("b", "Vale", "vans", "van", "dawn", case, 1, "4")
    c = fact("c", "Moss", "cartons", "carton", "dawn", case, 2, "85")
    d = fact("d", "Moss", "vans", "van", "dawn", case, 3, "5")
    d = d.model_copy(
        update={
            "observations": [
                d.observations[0].model_copy(
                    update={"fact": d.target.model_copy(update={"scope": "evening"})}
                )
            ]
        }
    )
    if len(case.sentences) == 4:
        src = case.sentences[3]
        actual = (
            d.target
            if "vans" in src.text
            else d.target.model_copy(update={"unit": "trailer", "relation": "trailers"})
        )
        d = d.model_copy(
            update={
                "observations": d.observations
                + [Observation(fact=actual, span=src.id, quote=src.text, value="4")]
            }
        )
    return plan(
        [a, b, c, d],
        [
            step("x", "divide", "a", "b"),
            step("y", "divide", "c", "d"),
            step("z", "gt", "x", "y"),
        ],
        "Vale",
        "Moss",
        "Vale",
    )


class ProofChecks(unittest.TestCase):
    def setUp(self):
        self.cases = [t[2] for t in s.preflight()]

    def test_01_binding_and_repair(self):
        missing = self.cases[0]
        unchecked, _ = evaluate(rate(missing), missing, ablate="ignore_scope")
        self.assertEqual(unchecked.answer, "Vale")
        for case, expected in zip(self.cases[:3], [None, "Moss", None]):
            d, t = evaluate(rate(case), case)
            self.assertEqual(d.answer, expected)
            self.assertEqual(t["rejected"][0]["mismatches"], ["scope"])
            self.assertNotIn("P3.S1", d.citations)
            if expected:
                unchecked, trace = evaluate(rate(case), case, ablate="ignore_scope")
                self.assertEqual(unchecked.decision, "ABSTAIN")
                self.assertTrue(trace["conflict"])
                self.assertEqual(t["computed"]["y"], "85/4")
                self.assertTrue(t["draft_changed"])
                self.assertIn("Answer = Moss", d.explanation)
                self.assertNotIn("P3.S1", d.explanation)
            else:
                self.assertEqual(d.gaps, ("Moss / vans / dawn / van",))

    def test_02_four_binding_fields(self):
        case = self.cases[0]
        a = rate(case).needs[0]
        for key in ("entity", "scope", "relation", "unit"):
            bad = a.observations[0].model_copy(
                update={"fact": a.target.model_copy(update={key: "other"})}
            )
            rejected = []
            self.assertIsNone(
                leaf(
                    a.model_copy(update={"observations": [bad]}), case.texts(), rejected
                ).value
            )
            self.assertEqual(rejected[0]["mismatches"], [key])

    def test_03_truth_tables(self):
        for op in ("and", "or"):
            for x, y in product((False, True, None), repeat=2):
                args = [
                    State(t, "bool", gaps=("missing",) if t is None else ())
                    for t in (x, y)
                ]
                values = {
                    (a and b if op == "and" else a or b)
                    for a, b in product(
                        *[(True, False) if t is None else (t,) for t in (x, y)]
                    )
                }
                self.assertIs(
                    combine(op, args).value,
                    next(iter(values)) if len(values) == 1 else None,
                )

    def test_04_decisive_negative(self):
        c = self.cases[7]
        rev = fact("r", "Elm", "revenue", "credit", "current", c, 4, "900")
        threshold = fact("t", "rebate", "maximum", "credit", "current", c, 1, "800")
        unknown = fact("u", "Elm", "other prerequisite", "bool", "current", c)
        p = plan(
            [rev, threshold, unknown],
            [step("x", "lt", "r", "t"), step("y", "and", "x", "u", rule=True)],
        )
        d, _ = evaluate(p, c)
        self.assertEqual(evaluate(p, c, ablate="require_all")[0].decision, "ABSTAIN")
        self.assertEqual((d.answer, set(d.citations)), ("No", {"P1.S1", "P4.S1"}))

    def test_05_direct_path(self):
        c = self.cases[13]
        a = fact("a", "Pine", "time", "minute", "race2", c, 1, "39")
        b = fact("b", "Dune", "time", "minute", "race2", c)
        direct = fact("d", "Pine", "shorter than Dune", "bool", "race2", c, 4, "true")
        p = plan(
            [a, b, direct],
            [step("x", "lt", "a", "b"), step("y", "alternate", "x", "d")],
            "Pine",
            "Dune",
        )
        d, _ = evaluate(p, c)
        self.assertEqual(evaluate(p, c, ablate="first_path")[0].decision, "ABSTAIN")
        self.assertEqual((d.answer, d.citations), ("Pine", ("P4.S1",)))
        self.assertTrue(
            combine("alternate", [State(False, "bool"), State(True, "bool")]).conflict
        )
        self.assertEqual(
            combine(
                "alternate",
                [
                    State(None, "bool", gaps=("a", "b")),
                    State(None, "bool", gaps=("c",)),
                ],
            ).gaps,
            ("c",),
        )

    def test_06_units_and_quotation(self):
        c = self.cases[4]
        a = fact("a", "Nilo", "peak", "kPa", "J", c, 1, "95")
        b = fact("b", "Karst", "peak", "MPa", "J", c, 4, "0.09")
        p = plan([a, b], [step("z", "gt", "a", "b")], "Nilo", "Karst", "Karst")
        d, t = evaluate(p, c)
        self.assertEqual((d.answer, t["computed"]["b"]), ("Nilo", "90"))
        for bad in ({"quote": "invented"}, {"value": "0.9"}):
            with self.assertRaises(ValueError):
                leaf(
                    b.model_copy(
                        update={
                            "observations": [b.observations[0].model_copy(update=bad)]
                        }
                    ),
                    c.texts(),
                    [],
                )
        with self.assertRaises(ValueError):
            combine("divide", [State(7, "item"), State(0, "unit")])

    def test_07_extracting_scope_wrong_is_not_detected(self):
        c = self.cases[0]
        p = rate(c)
        need = p.needs[-1]
        obs = need.observations[0].model_copy(update={"fact": need.target})
        bad = p.model_copy(
            update={
                "needs": [
                    *p.needs[:-1],
                    need.model_copy(update={"observations": [obs]}),
                ]
            }
        )
        # Negative control. When the reader mislabels the source, equality checks cannot catch it.
        self.assertEqual(evaluate(bad, c)[0].answer, "Vale")

    def test_07_prior_gate(self):
        from history_audit import inspect

        totals = inspect()["groups"]
        self.assertEqual(
            totals["flash"]["relaxed_false_answer"]
            - totals["flash"]["original_false_answer"],
            1,
        )


class Mock:
    def __init__(self):
        self.n = 0

    async def stream(self, cfg, body):
        self.n += 1
        prompt, request = body["messages"]
        payload = json.loads(request["content"])
        self_test = "Moss" in payload["question"]
        assert "case_id" not in payload and "reference" not in payload
        if not self_test:
            value = {}
        elif "options" in payload:
            value = {
                "id": next(
                    opt["id"]
                    for opt in payload["options"]
                    if "4 vans in the dawn" in opt["text"]
                )
            }
        else:
            case = next(x[2] for x in s.preflight() if x[2].visible() == payload)
            p = rate(case)
            d = evaluate(p, case)[0].model_dump(mode="json")
            if "compact program" in prompt["content"]:
                value = p.model_dump(mode="json")
            elif "flat checklist" in prompt["content"]:
                value = dict(
                    requirements=[
                        dict(claim="Vale", status="SUPPORTED", citations=["P1.S1"])
                    ],
                    diagnosis=d,
                )
            else:
                value = d
        yield dict(
            model=cfg.model,
            choices=[dict(delta=dict(content=canonical(value)), finish_reason="stop")],
            usage=dict(prompt_tokens=80, completion_tokens=40, total_tokens=120),
        )


class Workflow(unittest.TestCase):
    def test_09_errors_keep_planned_denominators(self):
        mock = Mock()
        with TemporaryDirectory() as tmp:
            report = asyncio.run(s.execute(Path(tmp), "mock", s.preflight(), 2, mock))
            self.assertEqual(mock.n, 240)
            for g in report["groups"].values():
                self.assertEqual(
                    [
                        g[k]
                        for k in (
                            "planned",
                            "errors",
                            "selection_missing",
                            "repair_missing",
                            "insufficient",
                            "sufficient",
                            "missing",
                            "recovered_proxy",
                        )
                    ],
                    [54, 45, 15, 15, 36, 18, 18, 3],
                )
            # Without scope, two negative variants answer and the positive conflicts.
            self.assertEqual(
                report["groups"]["pro/logic"]["ignore_scope_action_rescued"], 9
            )

    def test_08_scripted_pipeline(self):
        mock = Mock()
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            items = s.preflight()[:3]

            def run():
                return asyncio.run(s.execute(out, "mock", items, 2, mock))

            a = run()
            self.assertEqual(mock.n, 60)
            self.assertEqual(a, run())
            self.assertEqual(mock.n, 60)
            rows = [
                json.loads(x) for x in (out / "records.jsonl").read_text().splitlines()
            ]
            jobs = [
                json.loads(x) for x in (out / "reviews.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(jobs), 3)

            def judged(j):
                ok = j["reference"]["expected_action"] == "ANSWER"
                return dict(
                    alias=j["alias"],
                    inapplicable_operand=False if ok else None,
                    rating=dict(
                        decision_correct=True,
                        answer_correct=True if ok else None,
                        answer_supported=True if ok else None,
                        gap_coverage="not_applicable" if ok else "complete",
                        extra_gap_requests=None if ok else False,
                        justification="scripted test only",
                    ),
                )

            path = out / "mock_ratings"
            path.write_text("".join(canonical(judged(j)) + "\n" for j in jobs))
            summary, _ = assess(rows, items, path)
            for group in summary["groups"].values():
                self.assertEqual(
                    [
                        group[k]
                        for k in (
                            "planned",
                            "sufficient",
                            "grounded",
                            "strict_gap",
                            "recovered",
                            "tokens",
                        )
                    ],
                    [9, 3, 3, 3, 3, 1800],
                )
            path.write_text("")
            with self.assertRaises(ValueError):
                assess(rows, items, path)
            (out / "lost.pending").touch()
            with self.assertRaises(RuntimeError):
                run()


if __name__ == "__main__":
    unittest.main(verbosity=2)
