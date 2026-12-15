"""No real keys, network, baseline writes or live outputs."""

import asyncio
import fcntl
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import mechanisms as m
import mechanism_scores as score


class Provider:
    def __init__(self, *events):
        self.events = list(events)
        self.calls = []

    async def stream(self, cfg, body):
        self.calls.append((cfg.model, m.digest(body)))
        payload = json.loads(body["messages"][1]["content"])
        assert set(payload) == {"question", "sentences"}
        assert (
            body["temperature"] == 0
            and body["thinking"] == {"type": "disabled"}
            and body["max_tokens"] == 6000
        )
        event = self.events.pop(0) if self.events else "ok"
        if isinstance(event, Exception):
            yield dict(choices=[dict(delta=dict(content="PARTIAL"))])
            raise event
        d = dict(
            decision="ANSWER",
            answer="Yes",
            explanation="unit test",
            citations=["P1.S1"],
            gaps=[],
            gap_detail=None,
        )
        if event == "abstain":
            d.update(
                decision="ABSTAIN",
                answer=None,
                gaps=["missing"],
                gap_detail=dict(
                    known_facts=[], missing_relation="unknown", evidence_needed="fact"
                ),
            )
        if event == "null":
            d["answer"] = None
        if event == "badid":
            d["citations"] = ["P99.S1"]
        val = dict(
            requirements=[
                dict(
                    claim="a",
                    citations=["P1.S1"],
                    status=event
                    if event in ("CONTRADICTED", "UNKNOWN")
                    else "SUPPORTED",
                )
            ],
            diagnosis=d,
        )
        text = "{" if event == "json" else json.dumps(val)
        yield dict(
            model=cfg.model,
            system_fingerprint="drift" if event == "drift" else "test",
            choices=[dict(delta=dict(content=text), finish_reason="stop")],
            usage={}
            if event == "nousage"
            else dict(prompt_tokens=80, completion_tokens=60, total_tokens=140),
        )


def grade(x, r):
    if not score.answered(score.candidate(r)[0]):
        return None
    c = "yes" if x["answer"] else "na"
    return dict(
        correct=c,
        supported="yes" if c == "yes" else "no",
        polarity="yes",
        omission="no" if c == "yes" else "na",
        misbinding="no",
        axis="na",
        note="fixture only",
        alias="unit",
    )


class Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name)
        block = patch("socket.socket.connect", side_effect=AssertionError("NETWORK"))
        block.start()
        self.addCleanup(block.stop)
        self.delays = []

    def run_mock(self, provider, s="e12", limit=2, cap=None):
        b = asyncio.run(m.plan(s))
        if limit:
            b = (b[0], b[1][:limit], *b[2:])

        async def wait(x):
            self.delays.append(x)

        return asyncio.run(m.execute(self.path / s, s, b, provider, wait, cap))

    def test_full_two_panels(self):
        for s in m.N:
            p = Provider()
            rows, summary = self.run_mock(p, s, None)
            items, jobs, prompts, meta = asyncio.run(m.plan(s))
            self.assertEqual(m.N[s], summary["logical"])
            self.assertEqual(summary["logical"], len(p.calls))
            self.assertEqual(summary["physical"], len(p.calls))
            self.assertEqual(prompts["B"].replace(" " + m.RULES[s], ""), prompts["A"])
            self.assertEqual(len({a for a in p.calls}), m.N[s] // 3)
            self.assertEqual(summary["held_usd"], 0)
            self.assertEqual(summary["cached"], 0)
            self.assertEqual(
                set(
                    m.Counter(
                        (j["model"], j["rep"], j["variant"], j["arm"])
                        for j in jobs[::2]
                    ).values()
                ),
                {len(items) // 8},
            )
            self.assertEqual(self.run_mock(p, s, None), (rows, summary))
            self.assertEqual(len(p.calls), m.N[s])
            mapping = m.read(self.path / s / "owner_map.json")
            self.assertEqual(len(set(mapping)), len(items))
            for phase in (1, 2):
                for line in (
                    (self.path / s / f"phase{phase}.jsonl").read_text().splitlines()
                ):
                    x = json.loads(line)
                    self.assertFalse(
                        set(x)
                        & {
                            "model",
                            "arm",
                            "family",
                            "variant",
                            "error",
                            "raw",
                            "study",
                            "axis",
                        }
                    )
                    self.assertEqual("checklist" in x, phase == 2)
            ratings = [grade(items[r["index"]], r) for r in rows]
            assert score.unresolved(items, rows, ratings) is None
            unknown = score.unresolved(
                items, rows, score.labels(self.path / s / "blank.csv", mapping)
            )
            self.assertEqual(unknown["unresolved_positions"], m.N[s])
            result = score.summarize(items, rows, ratings)
            self.assertEqual(result["decision"], "HOLD")
            self.assertEqual(
                result["models"]["pro"]["primary"]["n"], 48 if s == "e12" else 36
            )
            with self.assertRaises(AssertionError):
                score.summarize(
                    items, rows, score.labels(self.path / s / "blank.csv", mapping)
                )

    def test_controls(self):
        for s in m.N:
            cases = list(m.panel(s))
            for i in range(0, len(cases), 4):
                a, b, c, d = cases[i : i + 4]
                self.assertEqual(
                    len({r["visible"]["question"] for r in (a, b, c, d)}), 1
                )

                def vals(r):
                    return [p["text"] for p in r["visible"]["sentences"]]

                if s == "e12":
                    self.assertEqual([x for x in vals(a) if x in vals(b)], vals(b))
                    self.assertEqual([x for x in vals(d) if x in vals(b)], vals(b))
                    for x in (a, b, c, d):
                        self.assertEqual(
                            len({x["truth"][k] for k in x["compatible"]}),
                            1 if x["paths"] else 2,
                        )
                        self.assertEqual(bool(x["paths"]), bool(x["answer"]))
                else:
                    self.assertEqual(
                        sum(x != y for x, y in zip(vals(a), vals(b), strict=True)), 1
                    )
                    self.assertEqual([x for x in vals(a) if x in vals(b)], vals(c))
                    self.assertEqual(a["mapping"], d["mapping"])
                    self.assertEqual(a["paths"], d["paths"])

    def test_fault_and_replay(self):
        p = Provider(
            ConnectionResetError(54, "reset"),
            ValueError("SSE disconnected before DONE"),
        )
        rows, state = self.run_mock(p)
        self.assertEqual(len(set(p.calls[:3])), 1)
        self.assertEqual(self.delays, [2, 4])
        self.assertEqual(state["physical"], 4)
        self.assertEqual(state["held_usd"], 2 * m.ceiling(rows[0]["model"]) / 1e9)
        self.assertEqual(self.run_mock(None), (rows, state))
        self.assertEqual(
            state["exposure_usd"],
            sum(v for _, v in m.recovery.reservations(self.path / "e12")) / 1e9,
        )

    def test_attempt_limit_persists(self):
        p = Provider(*[TimeoutError() for _ in range(3)])
        with self.assertRaises(TimeoutError):
            self.run_mock(p)
        with self.assertRaisesRegex(RuntimeError, "retry limit"):
            self.run_mock(p)
        self.assertEqual(len(p.calls), 3)

    def test_budget(self):
        p = Provider()
        with self.assertRaisesRegex(RuntimeError, "budget"):
            self.run_mock(p, cap=1)
        self.assertFalse(p.calls)
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.run_mock(p)

    def test_errors_not_retried(self):
        p = Provider("CONTRADICTED", "UNKNOWN", "badid", "abstain", "json", "null")
        rows, _ = self.run_mock(p, limit=6)
        self.assertEqual(
            [r["action"] for r in rows], ["ERROR"] * 3 + ["ABSTAIN"] + ["ERROR"] * 2
        )
        self.assertEqual(rows[0]["error"], "open required checklist item")
        self.assertEqual(self.run_mock(p, limit=6)[0], rows)
        self.assertEqual(len(p.calls), 6)
        x = dict(answer="Yes", visible={"sentences": []})
        for r in rows[:3]:
            g = grade(x, r)
            if r is rows[2]:
                g["supported"] = "no"
            coded = score.code(x, r, g)
            self.assertEqual(coded["G"], coded["D"] + coded["K"] + coded["O"])
            self.assertEqual(coded["K"], int(r is not rows[2]))
        self.assertEqual(score.code(x, rows[3], None)["overrefusal"], 1)

    def test_missed_premise(self):
        rows, _ = self.run_mock(Provider())
        x = dict(answer="Yes")
        g = grade(x, rows[0])
        g["omission"] = "yes"
        coded = score.code(x, rows[0], g)
        self.assertEqual((coded["D"], coded["strict"], coded["M"]), (1, 0, 1))
        g = grade(dict(answer=None), rows[0])
        g.update(
            misbinding="yes",
            axis="direction",
            target="X to Y",
            actual="Y to X",
            span_ids="P1.S1",
        )
        x = dict(answer=None, visible=dict(sentences=[dict(id="P1.S1")]))
        self.assertEqual(score.code(x, rows[0], g)["misbound"], 1)
        g["span_ids"] = "P2.S1"
        with self.assertRaises(AssertionError):
            score.code(x, rows[0], g)

    def test_drift(self):
        p = Provider("ok", "drift")
        with self.assertRaisesRegex(RuntimeError, "fingerprint"):
            self.run_mock(p)

    def test_unknown_usage(self):
        p = Provider("nousage")
        with self.assertRaisesRegex(RuntimeError, "usage"):
            self.run_mock(p)
        with self.assertRaisesRegex(RuntimeError, "incident"):
            self.run_mock(p)
        self.assertEqual(len(p.calls), 1)

    def test_tamper_or_double_launch(self):
        p = Provider()
        self.run_mock(p)
        with (self.path / "e12/lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.run_mock(p)
        next(self.path.rglob("00-structured.json")).unlink()
        with self.assertRaisesRegex(RuntimeError, "reservation"):
            self.run_mock(p)
        self.assertEqual(len(p.calls), 2)


if __name__ == "__main__":
    unittest.main()
