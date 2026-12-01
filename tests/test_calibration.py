import unittest

from src.calibration import agreement
from src.judge import Rating


def mark(supported):
    return Rating(
        decision_correct=True,
        answer_correct=True,
        answer_supported=supported,
        gap_coverage="not_applicable",
        extra_gap_requests=None,
        justification="fixture",
    )


class DevelopmentCalibration(unittest.TestCase):
    def test_paired_kappa_and_missing_outputs(self):
        human = {"a": mark(True), "b": mark(False), "c": mark(False)}
        judge = {"a": mark(True), "b": mark(True), "c": mark(False)}
        result = agreement([{"key": k} for k in "abcd"], human, judge)
        self.assertEqual(result["missing_judge"], ["d"])
        self.assertEqual(result["missing_human"], ["d"])
        support = result["fields"]["answer_supported"]
        self.assertEqual(support["value_disagreements"], ["b"])
        self.assertAlmostEqual(support["cohens_kappa"], 0.4)
        self.assertIsNone(result["fields"]["decision_correct"]["cohens_kappa"])
        self.assertEqual(result["fields"]["gap_coverage"]["both_inapplicable"], 3)

    def test_applicability_and_identity(self):
        result = agreement([{"key": "a"}], {"a": mark(True)}, {"a": mark(None)})
        report = result["fields"]["answer_supported"]
        self.assertEqual(report["applicability_disagreements"], ["a"])
        self.assertEqual(report["both_applicable"], 0)
        self.assertIsNone(report["agreement_rate"])
        with self.assertRaises(ValueError):
            agreement([], {"outside": mark(True)}, {})
