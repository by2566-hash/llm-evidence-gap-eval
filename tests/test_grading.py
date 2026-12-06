import json
import sqlite3
import tempfile
import unittest
from argparse import Namespace
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from src.contracts import Pool, canonical, digest
from src.grading import prepare, run as grading_run
from src.judge import Rating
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
                "evidence_rubric": "Check the register and appended [P4.S1].",
                "span_quotes": {"P4.S1": "Acorn evidence."},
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


class GradingBudget(unittest.IsolatedAsyncioTestCase):
    async def test_grading_rate_budget_db_enforces_max_usd_cap(self):
        rating = Rating(
            decision_correct=True,
            answer_correct=True,
            answer_supported=True,
            gap_coverage="not_applicable",
            extra_gap_requests=None,
            justification="ok",
        )
        calls = []

        class JudgeWire:
            async def stream(self, config, body):
                calls.append(body)
                yield {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "delta": {"content": rating.model_dump_json()},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                    },
                }

        pool = Pool(
            case_id=CASE.case_id,
            options=[
                {"id": str(i), "text": text}
                for i, text in enumerate(
                    ("Acorn evidence. Next sentence.", "Other A", "Other B", "Other C")
                )
            ],
        )
        job = {
            "key": "opaque",
            "stage": "repair",
            "case_id": CASE.case_id,
            "input_sha256": digest(CASE),
            "pool_sha256": digest(pool),
            "option_id": "0",
            "candidate": D.model_dump(mode="json"),
        }
        ref = {
            "case_id": CASE.case_id,
            "option_id": "0",
            "reference": {
                "expected_action": "ANSWER",
                "acceptable_answers": ["1998"],
                "missing_requirements": [],
                "evidence_rubric": "Check the register and appended [P4.S1].",
                "span_quotes": {"P4.S1": "Acorn evidence."},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in (
                ("jobs.jsonl", [job]),
                ("cases.jsonl", [CASE.model_dump(mode="json")]),
                ("pools.jsonl", [pool.model_dump(mode="json")]),
                ("refs.jsonl", [ref]),
            ):
                (root / name).write_text(
                    "\n".join(canonical(r) for r in rows) + "\n", encoding="utf-8"
                )
            budget_db = root / "judge_budget.sqlite3"
            args = Namespace(
                action="rate",
                jobs=root / "jobs.jsonl",
                cases=root / "cases.jsonl",
                pools=root / "pools.jsonl",
                references=root / "refs.jsonl",
                cache_dir=root / "cache1",
                budget_db=budget_db,
                max_usd=0.50,
            )
            with patch("src.model.HTTPTransport", return_value=JudgeWire()):
                out = [r async for r in grading_run(args)]
            self.assertEqual(len(out), 1)
            self.assertEqual(len(calls), 1)
            with closing(sqlite3.connect(budget_db)) as conn:
                rows = conn.execute("SELECT amount FROM reservations").fetchall()
            # gpt-4o-2024-11-20: 100*2500 + 20*10000 = 450,000 nanodollars
            self.assertEqual(rows, [(450000,)])

            # Cap below GPT-4o ceiling (330,000,000) blocks before calling transport
            args.cache_dir = root / "cache2"
            args.max_usd = 0.10
            with patch("src.model.HTTPTransport", return_value=JudgeWire()):
                with self.assertRaisesRegex(RuntimeError, "budget"):
                    _ = [r async for r in grading_run(args)]
            self.assertEqual(len(calls), 1)
