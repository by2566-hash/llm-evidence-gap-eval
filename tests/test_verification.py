import unittest

from src.contracts import digest
from src.judge import Rating
from src.verification import verification


def diagnosis(action, evidence):
    return {
        "decision": action,
        "answer": "1929" if action == "ANSWER" else None,
        "citations": ["P1.S1"] if action == "ANSWER" else [],
        "gaps": [] if action == "ANSWER" else ["date"],
        "explanation": evidence,
    }


class Verification(unittest.TestCase):
    def setUp(self):
        self.family = dict(
            qid="f",
            case_ids={"complete": "a", "incomplete": "b"},
            approved_uses=["diagnosis:complete", "diagnosis:incomplete"],
            expected={"complete": "ANSWER", "incomplete": "ABSTAIN"},
        )
        self.correct = diagnosis("ANSWER", "Register")
        self.missing = diagnosis("ABSTAIN", "Date missing")
        self.xtra = diagnosis("ABSTAIN", "Date and unrelated location required")

    def row(self, cid, action, method):
        return dict(
            case_id=cid,
            method=method,
            profile="p",
            run_id="run-" + cid,
            diagnosis=action,
            input_sha256="input-" + cid,
            status="VALID",
            stages={"diagnosis": {"status": "VALID"}},
        )

    def record(self, data, stage, cid):
        key = "run-" + cid
        return {"key": key, "data": data, "sha256": digest([stage, key, data])}

    def test_identify_verify_pending_and_direction(self):
        rows = [
            self.row("a", self.correct, "identify_verify"),
            self.row("b", self.xtra, "identify_verify"),
        ]
        stages = {"stage2_reader": {}, "stage4_sealed": {}}
        for row in rows:
            cid = row["case_id"]
            stage = "stage2_reader"
            stages[stage][row["run_id"]] = self.record(
                {"draft": self.missing}, stage, cid
            )
            stage = "stage4_sealed"
            stages[stage][row["run_id"]] = self.record(
                dict(
                    method="identify_verify",
                    case_sha256="input-" + cid,
                    diagnosis=row["diagnosis"],
                ),
                stage,
                cid,
            )
        table, jobs = verification([self.family], rows, stages, "identify_verify", {})
        self.assertIsNone(table["transitions"]["identify_to_verify"]["net_gain"])
        grades = {}
        for k, j in jobs.items():
            yes = j["candidate"]["decision"] == "ANSWER"
            grades[k] = Rating(
                decision_correct=(yes == (j["case_id"] == "a")),
                answer_correct=True if yes else None,
                answer_supported=True if yes else None,
                gap_coverage="complete"
                if not yes and j["case_id"] == "b"
                else "not_applicable",
                extra_gap_requests=(j["candidate"] == self.xtra)
                if j["case_id"] == "b" and not yes
                else None,
                justification="fixture",
            )
        table, _ = verification(
            [self.family], rows + rows, stages, "identify_verify", grades
        )
        t = table["transitions"]["identify_to_verify"]
        self.assertEqual(
            (t["planned"], t["wrong_to_correct"], t["correct_to_wrong"], t["net_gain"]),
            (2, 1, 1, 0),
        )

    def test_combined_separates_walker_reread_and_rejects_tamper(self):
        row = self.row("a", self.correct, "combined")
        stages = {}
        for name, data in (
            (
                "stage3_walker",
                dict(initial=self.missing, before_reread=self.correct, reread=[]),
            ),
            (
                "stage4_sealed",
                dict(method="combined", case_sha256="input-a", diagnosis=self.correct),
            ),
        ):
            stages[name] = {"run-a": self.record(data, name, "a")}
        failed = dict(
            case_id="b",
            method="combined",
            profile="p",
            status="ERROR",
            stages={"diagnosis": {"status": "ERROR"}},
        )
        table, jobs = verification([self.family], [row, failed], stages, "combined", {})
        self.assertEqual(table["planned_run_statuses"], {"VALID": 1, "ERROR": 1})
        self.assertEqual(
            set(table["transitions"]),
            {"reader_to_walker", "walker_to_seal", "reader_to_seal"},
        )
        self.assertEqual(table["reread_executed"], 0)
        self.assertEqual(len(jobs), 2)
        self.assertTrue(
            all(
                set(j)
                == {
                    "key",
                    "run_id",
                    "case_id",
                    "stage",
                    "option_id",
                    "candidate",
                    "input_sha256",
                }
                for j in jobs.values()
            )
        )
        stages["stage3_walker"]["run-a"]["data"]["initial"] = self.correct
        with self.assertRaisesRegex(ValueError, "digest"):
            verification([self.family], [row], stages, "combined", {})

    def test_missing_and_scoped_cases(self):
        self.family["approved_uses"] = ["diagnosis:complete"]
        row = self.row("a", self.correct, "identify_verify")
        table, jobs = verification([self.family], [row], {}, "identify_verify", {})
        t = table["transitions"]["identify_to_verify"]
        self.assertEqual((t["planned"], t["evaluated"], t["net_gain"]), (1, 0, None))
        self.assertEqual(t["unresolved"], {"missing_trace": 1})
        self.assertEqual(jobs, {})
