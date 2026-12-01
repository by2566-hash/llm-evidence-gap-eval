import unittest

from src.contracts import Pool, digest
from src.grading import prepare
from test_step2 import CASE, D


class BlindGrading(unittest.TestCase):
    def setUp(self):
        self.pool = Pool(
            case_id=CASE.case_id,
            options=[
                {"id": str(i), "text": text}
                for i, text in enumerate(
                    ("Acorn evidence. Next sentence.", "Other A", "Other B", "Other C")
                )
            ],
        )
        self.job = {
            "key": "opaque",
            "stage": "repair",
            "case_id": CASE.case_id,
            "input_sha256": digest(CASE),
            "pool_sha256": digest(self.pool),
            "option_id": "0",
            "candidate": D.model_dump(),
        }
        self.ref = {
            "case_id": CASE.case_id,
            "option_id": "0",
            "reference": {
                "expected_action": "ANSWER",
                "acceptable_answers": ["1998"],
                "missing_requirements": [],
                "evidence_rubric": "Check the register.",
            },
        }

    def test_only_the_selected_evidence_is_visible_and_citable(self):
        case, _, _ = prepare(
            [self.job], [CASE.model_dump()], [self.pool.model_dump()], [self.ref]
        )["opaque"]
        self.assertEqual(case.sentences[-1].id, "P4.S2")
        self.assertEqual(case.sentences[-2].text, "Acorn evidence.")
        self.assertFalse(any(s.text == "Other A" for s in case.sentences))

    def test_repair_requires_reference_and_pool_for_the_actual_pick(self):
        for job, references in [
            ({**self.job, "pool_sha256": "changed"}, [self.ref]),
            ({**self.job, "input_sha256": "changed"}, [self.ref]),
            (self.job, [{**self.ref, "option_id": None}]),
        ]:
            with self.subTest(job=job["key"]), self.assertRaises(ValueError):
                prepare(
                    [job], [CASE.model_dump()], [self.pool.model_dump()], references
                )
