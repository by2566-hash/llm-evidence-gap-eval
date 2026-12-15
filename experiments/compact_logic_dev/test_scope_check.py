"""Regression and negative controls for the isolated source-scope intervention."""

import unittest

from test_logic import fact, plan, rate, s, step
from logic import evaluate
from scope_check import checked, mismatch


def mislabeled(case):
    p = rate(case)
    need = p.needs[-1]
    first, *rest = need.observations
    node = need.model_copy(
        update={"observations": [first.model_copy(update={"fact": need.target}), *rest]}
    )
    return p.model_copy(update={"needs": [*p.needs[:-1], node]})


class SourceScope(unittest.TestCase):
    def test_triad(self):
        for (_, variant, case, *_), before, after in zip(
            s.preflight()[:3], ["Vale", None, "Vale"], [None, "Moss", None], strict=True
        ):
            with self.subTest(variant=variant):
                p = mislabeled(case)
                original, t = evaluate(p, case)
                self.assertEqual(original.answer, before)
                self.assertEqual(t["conflict"], variant == "effective")
                fixed, trace = checked(p, case)
                self.assertEqual(fixed.answer, after)
                self.assertEqual(fixed, evaluate(rate(case), case)[0])
                self.assertEqual(len(trace["source_scope_rejections"]), 1)
                self.assertFalse(trace["conflict"])
                self.assertNotIn("P3.S1", fixed.citations)
                self.assertEqual(evaluate(p, case)[0], original)

    def test_clean_extraction_unchanged(self):
        for _, _, case, *_ in s.preflight()[:3]:
            p = rate(case)
            d, t = checked(p, case)
            self.assertEqual(d, evaluate(p, case)[0])
            self.assertEqual(t["source_scope_rejections"], [])

    def test_different_events(self):
        for q, t, src in [
            ("What was output on Friday?", "Friday", "Output was 7 on Sunday."),
            (
                "What was the mass in batch 16?",
                "batch 16",
                "In batch 18, mass was 10 kg.",
            ),
            ("Who won heat B?", "heat B", "Nora won heat D."),
            ("Who won the round?", "X won the round.", "X won the preceding round."),
            ("What was the morning yield?", "morning", "Evening yield was 5."),
        ]:
            with self.subTest(src=src):
                self.assertIsNotNone(mismatch(q, t, src))

    def test_controls(self):
        for q, t, src in [
            ("What was output on Friday?", "Friday", "Output was 7 on Friday."),
            ("What was output on Friday?", "Friday", "Output was 7."),
            (
                "What was output on Friday?",
                "Friday",
                "Monitors ran on Friday and Saturday.",
            ),
            ("Which had more, Monday or Friday?", "Friday", "Output was 7 on Monday."),
            ("What was output on Friday?", "Monday", "Output was 7 on Monday."),
            (
                "What was output across weeks on Friday?",
                "Friday",
                "Output was 7 on Monday.",
            ),
            ("What was output in batch 01?", "batch 01", "Output in batch 1 was 4."),
            (
                "What happened in the next trial?",
                "the next trial",
                "It rose in the following trial.",
            ),
            ("What happened at dawn?", "dawn", "Morning output was 3."),
            ("Who signed on Tuesday?", "Tuesday", "It was signed in the next phase."),
        ]:
            with self.subTest(src=src):
                self.assertIsNone(mismatch(q, t, src))

    def test_unbound_quote_is_still_invalid(self):
        c = s.preflight()[0][2]
        p = mislabeled(c)
        node = p.needs[-1]
        wrong = node.observations[0].model_copy(update={"quote": "invented"})
        p = p.model_copy(
            update={
                "needs": [
                    *p.needs[:-1],
                    node.model_copy(update={"observations": [wrong]}),
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "Unbound quotation"):
            checked(p, c)

    def test_uses_full_span_not_only_cherry_picked_quote(self):
        c = s.preflight()[0][2]
        p = mislabeled(c)
        node = p.needs[-1]
        short = node.observations[0].model_copy(update={"quote": "5 vans"})
        p = p.model_copy(
            update={
                "needs": [
                    *p.needs[:-1],
                    node.model_copy(update={"observations": [short]}),
                ]
            }
        )
        self.assertEqual(checked(p, c)[0].decision, "ABSTAIN")

    def test_alternative_survives(self):
        c = s.preflight()[13][2]
        old = fact("wrong", "Dune", "shorter", "bool", "race 2", c, 3, "true")
        good = fact("right", "Pine", "shorter", "bool", "race 2", c, 4, "true")
        p = plan(
            [old, good],
            [step("rev", "not", "wrong"), step("x", "alternate", "rev", "right")],
            "Pine",
            "Dune",
        )
        self.assertEqual(evaluate(p, c)[0].decision, "ABSTAIN")
        d, t = checked(p, c)
        self.assertEqual((d.answer, d.citations), ("Pine", ("P4.S1",)))
        self.assertEqual(len(t["source_scope_rejections"]), 1)

    def test_replay_contract(self):
        from audit_scope import compare

        c = s.preflight()[0][2]
        p = mislabeled(c)
        d = evaluate(p, c)[0]
        row = {"diagnosis": d.model_dump(mode="json")}
        result = compare(c, row, p.model_dump(mode="json"))
        self.assertEqual(result["before"]["answer"], "Vale")
        self.assertEqual(result["after"]["decision"], "ABSTAIN")
        self.assertEqual(compare(c, {}, None)["status"], "prior_error")
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            compare(c, row, rate(c).model_dump(mode="json"))

    def test_live_archive_read_only(self):
        from audit_scope import historical

        result = historical()
        self.assertEqual(result["summary"]["drafts"], 144)
        self.assertEqual(result["summary"]["supported_claim_citation_pairs"], 370)
        self.assertEqual({x["family"] for x in result["flags"]}, {3})
        self.assertEqual(len(result["flags"]), 11)
        self.assertEqual(
            sum(x["sufficient"] and x["action"] == "ABSTAIN" for x in result["flags"]),
            4,
        )

    def test_limits(self):
        # Object mismatch alone is unaddressed and must not be described as covered.
        self.assertIsNone(
            mismatch("Who held the seal?", "seal", "The key changed hands.")
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
