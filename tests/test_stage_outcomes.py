import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.cli import main
from src.contracts import Diagnosis, Pool, canonical, digest
from src.judge import Rating, Reference, rate
from src.storage import Ledger
from test_step2 import CASE, D, FixtureTransport, update


class InterruptedTransport(FixtureTransport):
    def __init__(self):
        super().__init__()
        self.fail = None

    async def stream(self, config, body):
        prompt = body["messages"][0]["content"]
        if self.fail and prompt.startswith(self.fail):
            raise TimeoutError("fixture timeout")
        async for packet in super().stream(config, body):
            yield packet


class StageOutcomes(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.wire = InterruptedTransport()
        self.args = Namespace(
            out=root / "out",
            cases=root / "cases.jsonl",
            case_id=CASE.case_id,
            method="direct",
            pool=root / "pool.jsonl",
            without_gap=False,
            model="fixture",
            release="v1",
            key_env="NLP_TEST_FIXTURE_KEY",
            base_url="https://example.invalid",
            deepseek_settings=False,
            max_tokens=500,
            mode="stream",
            revoke_only=False,
            no_reread=False,
            from_stage2=None,
            oracle_option_id=None,
        )
        self.args.cases.write_text(CASE.model_dump_json())
        self.options = [
            {"id": f"option-{i}", "text": f"Fragment {i}."} for i in range(4)
        ]
        self.args.pool.write_text(
            canonical(dict(case_id=CASE.case_id, options=self.options))
        )

    async def invoke(self):
        capture = io.StringIO()
        with (
            patch("src.model.HTTPTransport", return_value=self.wire),
            redirect_stdout(capture),
        ):
            exit_code = await main(self.args)
        record = json.loads(capture.getvalue())
        self.assertEqual(
            record,
            json.loads(
                (self.args.out / "attempts" / (record["attempt"] + ".json")).read_text()
            ),
        )
        return exit_code, record

    def statuses(self, record):
        return [
            record["stages"][s]["status"] for s in ("diagnosis", "selection", "repair")
        ]

    async def test_sealed_diagnosis_survives_selection_error(self):
        self.wire.fail = "Pick the single"
        code, record = await self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(
            (record["status"], record["attempt_status"]), ("VALID", "ERROR")
        )
        self.assertEqual(self.statuses(record), ["VALID", "ERROR", "BLOCKED"])
        self.assertEqual(record["error_stage"], "selection")
        self.assertEqual(Ledger(self.args.out).open_seal(record["run_id"], CASE), D)
        self.assertNotIn("selection", record)

    async def test_reanswer_failure_preserves_pick_and_retry_deduplicates(self):
        self.wire.fail = "Reassess the question"
        code, first = await self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(self.statuses(first), ["VALID", "VALID", "ERROR"])
        self.assertEqual(first["selection"], "option-0")
        ledger = Ledger(self.args.out)
        selected = ledger.read("stage5_repair", first["selection_key"])["data"]
        self.assertEqual(first["input_sha256"], digest(CASE))
        self.assertEqual(
            first["pool_sha256"],
            digest(Pool(case_id=CASE.case_id, options=self.options)),
        )
        self.assertEqual(
            (selected["event"], selected["selected"]), ("selection", "option-0")
        )
        self.wire.fail = None
        code, retry = await self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(self.statuses(retry), ["VALID", "VALID", "VALID"])
        self.assertEqual(first["selection_key"], retry["selection_key"])
        self.assertEqual(first["profile"], retry["profile"])
        events = [
            json.loads(line)["data"]
            for line in (self.args.out / "stage5_repair.jsonl").read_text().splitlines()
        ]
        self.assertCountEqual([e["event"] for e in events], ["selection", "repair"])
        self.assertEqual(retry["repair"]["decision"], "ANSWER")

    async def test_oracle_uses_same_answerer_without_selector(self):
        self.args.oracle_option_id = "option-0"
        code, oracle = await self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(self.statuses(oracle), ["VALID", "NOT_REQUESTED", "VALID"])
        self.assertEqual(oracle["repair_mode"], "oracle")
        self.assertNotIn("selection", oracle)
        self.assertFalse(any("option-0" in canonical(b) for b in self.wire.bodies))
        self.assertEqual([r["stage"] for r in oracle["calls"]], ["direct", "answerer"])
        self.args.oracle_option_id = None
        code, selected = await self.invoke()
        self.assertNotEqual(oracle["selection_key"], selected["selection_key"])
        self.assertEqual(code, 0)
        self.assertEqual(oracle["repair"], selected["repair"])
        self.assertTrue(selected["calls"][-1]["cached"])

    async def test_invalid_oracle_is_a_repair_error(self):
        self.args.oracle_option_id = "outside-the-pool"
        code, record = await self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(self.statuses(record), ["VALID", "NOT_REQUESTED", "ERROR"])
        self.assertEqual([r["stage"] for r in record["calls"]], ["direct"])

    async def test_failed_first_call_blocks_downstream(self):
        self.wire.fail = "Answer if"
        code, record = await self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(self.statuses(record), ["ERROR", "BLOCKED", "BLOCKED"])
        self.assertEqual(record["error_stage"], "diagnosis")


class JudgeDimensions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.reference = Reference(
            expected_action="ABSTAIN",
            acceptable_answers=(),
            missing_requirements=("Acorn's registration year",),
            evidence_rubric="Registration must be attributed to Acorn; unrelated personal details are unnecessary.",
        )
        self.diagnosis = Diagnosis(
            decision="ABSTAIN",
            answer=None,
            citations=(),
            gaps=("Acorn's registration year", "the registrar's shoe size"),
            explanation="Require both details.",
        )
        self.rating = Rating(
            decision_correct=True,
            answer_correct=None,
            answer_supported=None,
            gap_coverage="complete",
            extra_gap_requests=True,
            justification="The shoe size is not needed to date the registration.",
        )

    async def test_anonymous_judge_retains_complete_coverage_and_extra_requests(self):
        parent = self

        class JudgeTransport:
            async def stream(self, config, body):
                data = json.loads(body["messages"][1]["content"])
                parent.assertEqual(
                    set(data), {"question", "sentences", "candidate", "reference"}
                )
                yield {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "delta": {"content": parent.rating.model_dump_json()},
                        }
                    ]
                }

        with tempfile.TemporaryDirectory() as tmp:
            result, _ = await rate(
                Ledger(tmp), CASE, self.diagnosis, self.reference, JudgeTransport()
            )
        self.assertEqual(result.gap_coverage, "complete")
        self.assertTrue(result.extra_gap_requests)
        with self.assertRaisesRegex(ValueError, "extra gap"):
            update(result, extra_gap_requests=None).check(
                self.diagnosis, self.reference
            )

    def test_correct_answer_and_support_are_independent(self):
        sufficient = update(
            self.reference, expected_action="ANSWER", acceptable_answers=("1998",)
        )
        unsupported = update(
            self.rating,
            answer_correct=True,
            answer_supported=False,
            gap_coverage="not_applicable",
            extra_gap_requests=None,
        )
        self.assertEqual(unsupported.check(D, sufficient), unsupported)
        with self.assertRaisesRegex(ValueError, "support applies"):
            update(unsupported, answer_supported=None).check(D, sufficient)
