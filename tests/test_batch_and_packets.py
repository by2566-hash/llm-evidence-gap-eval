"""Unit tests for reread fallback hardening, batch runner stop-loss/resume, and Test+Probe packets."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from src import batch as batch_mod  # noqa: E402
from src.contracts import BlindCase, Span  # noqa: E402
from src.model import Config, Model  # noqa: E402
from src.pipeline import Runner  # noqa: E402
from src.storage import Ledger  # noqa: E402
from step2 import build_test_packets as pkt  # noqa: E402


class RereadFallbackTransport:
    """Returns a valid Walker decision and an invalid reread attempting to reinstate a rejected link."""

    def __init__(self, case: BlindCase):
        self.case = case
        self.calls = 0

    async def stream(self, config, body):
        self.calls += 1
        prompt = body["messages"][0]["content"]
        node = {
            "id": "q",
            "kind": "LOOKUP",
            "claim": "registration year of Acorn",
            "evidence_needed": "official register entry stating Acorn's registration year",
            "children": [],
            "requires": [],
            "result_from": None,
            "op": None,
            "labels": [],
        }
        graph = {"root": "q", "nodes": [node]}
        bad = {
            "node": "q",
            "verdict": "SUPPORTS",
            "value": "1999",
            "span": "P1.S1",
            "quote": self.case.sentences[0].text,
            "bindings": {},
            "trap": None,
            "target": False,
        }
        if prompt.startswith("List sufficient proof paths"):
            text = json.dumps({"paths": [graph]})
        elif prompt.startswith("Read the context and expand"):
            text = json.dumps(
                {
                    "event": "path_ready",
                    "path_id": "p1",
                    "version": 1,
                    "graph": graph,
                    "links": [bad],
                }
            )
        elif prompt.startswith(("Verify every link", "Only remove or mark")):
            text = json.dumps(
                {
                    "actions": [
                        {
                            "index": 0,
                            "node": "q",
                            "span": "P1.S1",
                            "action": "WRONG_ATTRIBUTE",
                            "reason": "sentence gives service year, not registration year",
                        }
                    ]
                }
            )
        elif prompt.startswith("Read the original evidence"):
            text = json.dumps({"additions": [{"path_id": "p1", "links": [bad]}]})
        else:
            raise AssertionError(f"unexpected prompt: {prompt[:60]}")
        yield {"model": config.model, "choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
        yield {
            "model": config.model,
            "choices": [],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }


class DirectAnswerTransport:
    """Always returns a valid grounded ANSWER for direct baseline testing."""

    async def stream(self, config, body):
        payload = {
            "decision": "ANSWER",
            "answer": "1998",
            "citations": ["P1.S1"],
            "gaps": [],
            "explanation": "The register dates Acorn to 1998.",
            "gap_detail": None,
        }
        yield {"model": config.model, "choices": [{"delta": {"content": json.dumps(payload)}, "finish_reason": "stop"}]}
        yield {
            "model": config.model,
            "choices": [],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
        }


class FailingDirectTransport:
    """Always returns malformed JSON to verify batch runner stop-loss."""

    async def stream(self, config, body):
        yield {"model": config.model, "choices": [{"delta": {"content": "{not json"}, "finish_reason": "stop"}]}
        yield {
            "model": config.model,
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }


class Stage4EngineeringTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_reread_falls_back_to_before_reread_and_logs_rejection(self):
        case = BlindCase(
            case_id="reread_fallback_case",
            question="When was Acorn registered?",
            sentences=(Span(id="P1.S1", text="Acorn entered service in 1999."),),
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = Ledger(Path(tmp))
            model = Model(store, Config(), transport=RereadFallbackTransport(case))
            runner = Runner(model)
            run_id, diagnosis = await runner.run(case, "combined", allow_edit=False, reread=True)
            self.assertEqual(diagnosis.decision, "ABSTAIN")
            stage3 = store.read("stage3_walker", run_id)["data"]
            self.assertEqual(stage3["before_reread"]["decision"], "ABSTAIN")
            self.assertIn("reinstate", stage3["reread_rejection"])
            # Revoked trap value 1999 must not leak into sealed diagnosis
            self.assertNotIn("1999", diagnosis.explanation)

    async def test_batch_runner_resume_and_stoploss(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cases_file = tmp_path / "cases.jsonl"
            c1 = BlindCase(
                case_id="c_one",
                question="When was Acorn registered?",
                sentences=(Span(id="P1.S1", text="The register dates Acorn to 1998."),),
            )
            c2 = BlindCase(
                case_id="c_two",
                question="When was Acorn registered?",
                sentences=(Span(id="P1.S1", text="The register dates Acorn to 1998."),),
            )
            c3 = BlindCase(
                case_id="c_three",
                question="When was Acorn registered?",
                sentences=(Span(id="P1.S1", text="The register dates Acorn to 1998."),),
            )
            cases_file.write_text(
                "\n".join(c.model_dump_json() for c in (c1, c2, c3)) + "\n",
                encoding="utf-8",
            )

            # 1) Full valid run + resume skips all completed
            out_ok = tmp_path / "run_ok"
            wire = DirectAnswerTransport()
            base_args = dict(
                cases=cases_file,
                case_ids=None,
                case_ids_file=None,
                methods="direct",
                out=out_ok,
                mode="stream",
                revoke_only=True,
                no_reread=False,
                pool=None,
                without_gap=False,
                model="deepseek-flash",
                base_url="https://api.deepseek.com",
                release="DeepSeek-V4.1-Flash-1017",
                key_env="DEEPSEEK_API_KEY",
                deepseek_settings=True,
                max_tokens=6000,
                budget_db=None,
                max_usd=None,
                skip_completed=True,
                max_consecutive_errors=2,
                max_error_rate=0.20,
                min_attempts_for_rate=5,
            )
            s1 = await batch_mod.run_batch(Namespace(**base_args), transport=wire)
            self.assertEqual(s1["executed"], 3)
            self.assertEqual(s1["valid"], 3)
            self.assertEqual(s1["skipped"], 0)
            self.assertIsNone(s1["aborted_reason"])

            s2 = await batch_mod.run_batch(Namespace(**base_args), transport=wire)
            self.assertEqual(s2["executed"], 0)
            self.assertEqual(s2["skipped"], 3)

            # 2) Consecutive error stop-loss aborts after 2 errors (does not run 3rd)
            out_fail = tmp_path / "run_fail"
            fail_args = Namespace(**{**base_args, "out": out_fail})
            s3 = await batch_mod.run_batch(fail_args, transport=FailingDirectTransport())
            self.assertEqual(s3["executed"], 2)
            self.assertEqual(s3["errors"], 2)
            self.assertEqual(s3["aborted_reason"], "stop_loss_consecutive_errors:2")

    async def test_partial_selector_approval_and_resume(self):
        from src.evaluation import CONDITIONS, frozen_test_ids
        from test_step2 import CASE, FixtureTransport

        families = [
            {"case_ids": {c: prefix + c for c in CONDITIONS}, "approved_uses": uses}
            for prefix, uses in (("a", ["diagnosis:complete"]), ("b", ["selection"]),
                                 ("c", ["recovery:selector"]), ("d", ["recovery:oracle"]))
        ]
        manifests = frozen_test_ids(families)
        self.assertEqual(manifests["test_all_case_ids.txt"], ["acomplete"])
        self.assertEqual(manifests["test_incomplete_ids.txt"], ["bincomplete", "cincomplete"])
        self.assertEqual(manifests["test_selector_repair_ids.txt"], ["cincomplete"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases, pools, ids = (root / n for n in ("cases", "pool", "repair_ids"))
            cases.write_text(CASE.model_dump_json())
            options = [{"id": str(i), "text": f"New paragraph number {i}."} for i in range(4)]
            pools.write_text(json.dumps({"case_id": CASE.case_id, "options": options}))
            ids.write_text("")
            args = batch_mod.build_parser().parse_args([
                "--cases", str(cases), "--pool", str(pools), "--out", str(root),
                "--repair-ids-file", str(ids), "--methods", "direct", "--skip-completed"])
            wire = FixtureTransport()
            first = await batch_mod.run_batch(args, transport=wire)
            self.assertEqual(first["valid"], 1)
            record = json.loads(next((root / "attempts").glob("*.json")).read_text())
            self.assertEqual(record["stages"]["selection"]["status"], "VALID")
            self.assertEqual(record["stages"]["repair"]["status"], "NOT_REQUESTED")
            self.assertNotIn("repair", record)
            self.assertEqual((await batch_mod.run_batch(args, transport=wire))["skipped"], 1)
            ids.write_text(CASE.case_id)
            self.assertEqual((await batch_mod.run_batch(args, transport=wire))["valid"], 1)

    def test_test_probe_packets_and_html_preview_integrity(self):
        out_dir = ROOT / "step2/reviewer_packets_test"
        for name in ("A_first_pass.zip", "B_first_pass.zip", "C_hold_followups.zip"):
            self.assertTrue((out_dir / name).exists(), f"missing {name}")

        test_keys = json.loads((ROOT / "step2/preview_test/owner/key.json").read_text())
        probe_keys = json.loads((ROOT / "step2/preview_probes/owner/key.json").read_text())
        all_keys = test_keys + probe_keys
        probe_qids = {pk["qid"] for pk in probe_keys}
        self.assertEqual(len(test_keys), 12)
        self.assertEqual(len(probe_keys), 3)
        for pk in probe_keys:
            self.assertIn("train", pk["source"])
            self.assertEqual(pk["omitted_negative_units"], [])

        # Zero leakage + Test-only decoupling inside blind A/B first_pass packets
        for rev in ("A", "B"):
            with zipfile.ZipFile(out_dir / f"{rev}_first_pass.zip") as zf:
                self.assertEqual(
                    sorted(zf.namelist()), ["README.txt", "materials.md", "ratings.csv"]
                )
                readme = zf.read("README.txt").decode("utf-8")
                self.assertIn("0.1 min", readme)
                self.assertIn("接纳题干给定前提", readme)
                mat = zf.read("materials.md").decode("utf-8")
                self.assertNotIn("should_preserve_tree", mat)
                self.assertNotIn("allowed_mutable_nodes", mat)
                for pqid in probe_qids:
                    self.assertNotIn(pqid, mat)
                rows = list(csv.DictReader(io.StringIO(zf.read("ratings.csv").decode("utf-8-sig"))))
                self.assertEqual(len(rows), 12)

        with zipfile.ZipFile(out_dir / "C_hold_followups.zip") as zf:
            cw = list(csv.DictReader(io.StringIO(zf.read("crosswalk.csv").decode("utf-8-sig"))))
            adj = list(csv.DictReader(io.StringIO(zf.read("adjudication.csv").decode("utf-8-sig"))))
            vmap = list(csv.DictReader(io.StringIO(zf.read("variant_span_map.csv").decode("utf-8-sig"))))
            self.assertEqual(len(adj), 12)
            # 2 reviewers * (12 first_pass + 12 selection + 36 variants) = 120 rows
            self.assertEqual(len(cw), 120)
            self.assertEqual({r["qid"] for r in adj} & probe_qids, set())
            self.assertEqual({r["qid"] for r in cw} & probe_qids, set())
            # variant_span_map.csv maps every span of all 12*2 repair variants to runtime span IDs
            mapped_pairs = {(r["qid"], r["condition"]) for r in vmap}
            self.assertEqual(len(mapped_pairs), 24)
            self.assertTrue(any(r["variant_span_id"] != r["runtime_span_id"] for r in vmap))

        # Verify byte-for-byte reproducibility of packet generator
        with tempfile.TemporaryDirectory() as tmp:
            pkt.make_test_packets(ROOT / "step2/preview_test", out=Path(tmp))
            for name in ("A_first_pass.zip", "B_first_pass.zip", "C_hold_followups.zip"):
                self.assertEqual((Path(tmp) / name).read_bytes(), (out_dir / name).read_bytes())

        # Verify HTML preview contains all 15 QIDs (12 Test + 3 Probes) and accurate header
        html_path = ROOT / "step2/NLP1011_Test_Probes_Review.html"
        self.assertTrue(html_path.exists())
        html_txt = html_path.read_text(encoding="utf-8")
        self.assertIn("纯净 Test 池（12 题", html_txt)
        self.assertIn("独立全文规则探针（3 题）", html_txt)
        for k in all_keys:
            self.assertIn(k["qid"], html_txt)

    def test_closure_derive_human_dates_and_ambiguity(self):
        from src.closure import derive
        from src.contracts import Node

        earlier = Node(
            id="cmp",
            kind="DERIVE",
            claim="Which director was born earlier?",
            children=("a", "b"),
            op="earlier",
            labels=("Phalitamsha", "Gladiators Seven"),
        )
        younger = Node(
            id="cmp2",
            kind="DERIVE",
            claim="Which film's director is younger?",
            children=("a", "b"),
            op="greater",
            labels=("Phalitamsha", "Gladiators Seven"),
        )
        equal = Node(
            id="eq",
            kind="DERIVE",
            claim="Same date?",
            children=("a", "b"),
            op="equal",
        )
        self.assertEqual(derive(earlier, ["1 December 1933", "12 June 1929"]), "Gladiators Seven")
        self.assertEqual(derive(younger, ["1 December 1933", "12 June 1929"]), "Phalitamsha")
        self.assertEqual(derive(younger, ["September 21, 1891", "June 16, 1962"]), "Gladiators Seven")
        self.assertEqual(derive(earlier, ["1929", "1 December 1933"]), "Phalitamsha")
        self.assertIsNone(derive(earlier, ["1933", "1 December 1933"]))
        self.assertEqual(derive(equal, ["1 December 1933", "1933-12-01"]), "true")

    async def test_parse_stream_fences_v4_pro_pricing_and_skip_errored(self):
        from src.contracts import canonical
        from src.flash_pilot import BudgetTransport, MODEL_PRICING
        from src.model import Config
        from src.pipeline import parse_stream

        # 1) parse_stream skips markdown code-fence delimiter lines cleanly
        path_json = json.dumps(
            {
                "event": "path_ready",
                "path_id": "p1",
                "version": 1,
                "graph": {
                    "root": "q",
                    "nodes": [
                        {
                            "id": "q",
                            "kind": "LOOKUP",
                            "claim": "Date",
                            "evidence_needed": "Date",
                        }
                    ],
                },
                "links": [],
            }
        )

        async def fenced_chunks():
            yield "```"
            yield "json\n"
            yield json.dumps(json.loads(path_json), indent=2) + "\n"
            yield "```"

        parsed = [p async for p in parse_stream(fenced_chunks())]
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].path_id, "p1")

        # 2) deepseek-v4-pro pricing & max_concurrency=1
        self.assertIn("deepseek-v4-pro", MODEL_PRICING)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = Config(model="deepseek-v4-pro", release_tag="DeepSeek-V4-Pro", max_tokens=6000)
            bt = BudgetTransport(
                tmp_path / "b.sqlite3",
                None,
                cap_nanodollars=5_000_000_000,
                expected_config=cfg,
                max_concurrency=1,
            )
            self.assertEqual(bt.ceiling_for(cfg), 1_048_576 * 1320 + 6000 * 3960)
            self.assertEqual(bt.slots._value, 1)

            # 3) --skip-errored skips deterministic cached ERROR on resume
            cases_file = tmp_path / "cases.jsonl"
            cases = [
                BlindCase(case_id="c1", question="When?", sentences=[Span(id="P1.S1", text="1998.")]),
                BlindCase(case_id="c2", question="When?", sentences=[Span(id="P1.S1", text="1998.")]),
            ]
            cases_file.write_text("\n".join(canonical(c) for c in cases) + "\n", encoding="utf-8")
            out_dir = tmp_path / "run_err"
            err_args = dict(
                cases=cases_file,
                case_ids=None,
                case_ids_file=None,
                methods="direct",
                out=out_dir,
                mode="stream",
                revoke_only=True,
                no_reread=False,
                pool=None,
                without_gap=False,
                model="deepseek-flash",
                base_url="https://api.deepseek.com",
                release="DeepSeek-V4.1-Flash-1017",
                key_env="DEEPSEEK_API_KEY",
                deepseek_settings=True,
                max_tokens=6000,
                budget_db=None,
                max_usd=None,
                max_concurrency=1,
                skip_completed=True,
                skip_errored=True,
                max_consecutive_errors=1,
                max_error_rate=0.5,
                min_attempts_for_rate=5,
            )
            s1 = await batch_mod.run_batch(Namespace(**err_args), transport=FailingDirectTransport())
            self.assertEqual(s1["executed"], 1)
            self.assertEqual(s1["errors"], 1)
            s2 = await batch_mod.run_batch(Namespace(**err_args), transport=FailingDirectTransport())
            self.assertEqual(s2["skipped"], 1)
            self.assertEqual(s2["executed"], 1)


class Step7PreHardeningTests(unittest.IsolatedAsyncioTestCase):
    def test_split_arm_directories_compatible_with_arm_events_and_mixed_dir_fails(self):
        from src.evaluation import arm_events

        script_txt = (ROOT / "scripts/run_frozen_test.sh").read_text(encoding="utf-8")
        for arm_dir in (
            "arms/main_with_gap",
            "arms/selector_without_gap",
            "arms/oracle_recovery",
            "arms/probes_revoke_only",
            "arms/probes_allow_edit",
        ):
            self.assertIn(arm_dir, script_txt)
        self.assertIn("seed_cache_only", script_txt)
        self.assertIn("--oracle-option-id", script_txt)

        fam = {
            "qid": "q1",
            "case_ids": {
                "complete": "c_comp",
                "incomplete": "c_inc",
                "repair-correct": "c_rc",
                "repair-ineffective": "c_ri",
            },
            "approved_uses": [
                "diagnosis:complete",
                "diagnosis:incomplete",
                "diagnosis:repair-correct",
                "diagnosis:repair-ineffective",
                "selection",
                "recovery:selector",
            ],
            "expected": {
                "complete": "ANSWER",
                "incomplete": "ABSTAIN",
                "repair-correct": "ANSWER",
                "repair-ineffective": "ABSTAIN",
            },
            "effective_options": ["opt_pos"],
        }
        diag = {
            "decision": "ABSTAIN",
            "answer": None,
            "citations": [],
            "gaps": ["missing date"],
            "explanation": "Date missing.",
            "gap_detail": None,
        }
        row_with_gap = {
            "case_id": "c_inc",
            "method": "combined",
            "run_id": "r1",
            "input_sha256": "h1",
            "pool_sha256": "p1",
            "profile": "deepseek-v3-2025-03-24",
            "allow_edit": False,
            "repair_mode": "selector",
            "with_gap": True,
            "diagnosis": diag,
            "selection": "opt_pos",
            "repair": {
                "decision": "ANSWER",
                "answer": "1998",
                "citations": ["P1.S1"],
                "gaps": [],
                "explanation": "Now grounded.",
                "gap_detail": None,
            },
            "stages": {
                "diagnosis": {"status": "VALID"},
                "selection": {"status": "VALID"},
                "repair": {"status": "VALID"},
            },
        }
        row_without_gap = {
            **row_with_gap,
            "with_gap": False,
        }
        row_allow_edit = {
            **row_with_gap,
            "allow_edit": True,
        }
        row_conflicting_run = {
            **row_with_gap,
            "run_id": "r2",
        }

        # Isolated arms pass cleanly
        jobs_a, jobs_b = {}, {}
        ev_a, _, meta_a = arm_events([row_with_gap], "combined", [fam], jobs_a)
        ev_b, _, meta_b = arm_events([row_without_gap], "combined", [fam], jobs_b)
        self.assertEqual(meta_a["profile"], "deepseek-v3-2025-03-24")
        self.assertIs(meta_a["with_gap"], True)
        self.assertIs(meta_b["with_gap"], False)
        self.assertIs(meta_a["allow_edit"], False)
        self.assertEqual(ev_a["c_inc", "selection"].value, "opt_pos")
        self.assertEqual(ev_b["c_inc", "selection"].value, "opt_pos")

        # Mixed with_gap in the same arm raises ValueError
        with self.assertRaisesRegex(ValueError, "mixed model profiles or selector settings"):
            arm_events([row_with_gap, row_without_gap], "combined", [fam], {})

        # Mixed allow_edit in the same arm raises ValueError
        with self.assertRaisesRegex(ValueError, "mixed model profiles or selector settings"):
            arm_events([row_with_gap, row_allow_edit], "combined", [fam], {})

        # Conflicting run_id outputs in the same arm raises ValueError
        with self.assertRaisesRegex(ValueError, "conflicting successful outputs"):
            arm_events([row_with_gap, row_conflicting_run], "combined", [fam], {})

    def test_rating_strict_bool_rejects_coercion(self):
        from pydantic import ValidationError
        from src.judge import Rating

        valid = Rating.model_validate(
            {
                "decision_correct": True,
                "answer_correct": True,
                "answer_supported": False,
                "gap_coverage": "not_applicable",
                "extra_gap_requests": None,
                "justification": "Grounded check.",
            }
        )
        self.assertIs(valid.decision_correct, True)
        self.assertIs(valid.answer_supported, False)

        for field, bad_val in (
            ("decision_correct", "true"),
            ("decision_correct", 1),
            ("answer_correct", "false"),
            ("answer_supported", 0),
            ("extra_gap_requests", "false"),
            ("extra_gap_requests", 1),
        ):
            payload = {
                "decision_correct": True,
                "answer_correct": None,
                "answer_supported": None,
                "gap_coverage": "complete",
                "extra_gap_requests": False,
                "justification": "Check.",
            }
            payload[field] = bad_val
            with self.assertRaises(ValidationError, msg=f"{field}={bad_val!r} must fail"):
                Rating.model_validate(payload)

    async def test_grading_rate_requires_budget_and_prepare_checks_reference_anchors(self):
        import subprocess
        from src import grading
        from src.contracts import Diagnosis

        case = BlindCase(
            case_id="c1",
            question="When was Acorn founded?",
            sentences=(Span(id="P1.S1", text="Acorn was founded in 1998."),),
        )
        ans_diag = Diagnosis(
            decision="ANSWER",
            answer="1998",
            citations=("P1.S1",),
            gaps=(),
            explanation="Founded in 1998.",
        )
        abs_diag = Diagnosis(
            decision="ABSTAIN",
            answer=None,
            citations=(),
            gaps=("founding year",),
            explanation="Missing founding year.",
        )
        job_ans = {
            "key": "k_ans",
            "case_id": "c1",
            "stage": "diagnosis",
            "option_id": None,
            "candidate": ans_diag.model_dump(mode="json"),
        }
        job_abs = {
            "key": "k_abs",
            "case_id": "c1",
            "stage": "diagnosis",
            "option_id": None,
            "candidate": abs_diag.model_dump(mode="json"),
        }
        cases_rows = [case.model_dump(mode="json")]

        # ANSWER with empty or whitespace-only acceptable_answers fails prepare()
        for bad_answers in ([], ["   ", "\t\n"]):
            with self.assertRaisesRegex(ValueError, "non-empty non-blank acceptable_answers"):
                grading.prepare(
                    [job_ans],
                    cases_rows,
                    [],
                    [
                        {
                            "case_id": "c1",
                            "option_id": None,
                            "reference": {
                                "expected_action": "ANSWER",
                                "acceptable_answers": bad_answers,
                                "missing_requirements": [],
                                "evidence_rubric": "Needs [P1.S1].",
                            },
                        }
                    ],
                )

        # ABSTAIN with empty or whitespace-only missing_requirements fails prepare()
        for bad_reqs in ([], ["  "]):
            with self.assertRaisesRegex(ValueError, "non-empty non-blank missing_requirements"):
                grading.prepare(
                    [job_abs],
                    cases_rows,
                    [],
                    [
                        {
                            "case_id": "c1",
                            "option_id": None,
                            "reference": {
                                "expected_action": "ABSTAIN",
                                "acceptable_answers": [],
                                "missing_requirements": bad_reqs,
                                "evidence_rubric": "Missing founding year.",
                            },
                        }
                    ],
                )

        # evidence_rubric citing unknown [Px.Sy] span fails prepare()
        with self.assertRaisesRegex(ValueError, "absent from runtime case"):
            grading.prepare(
                [job_ans],
                cases_rows,
                [],
                [
                    {
                        "case_id": "c1",
                        "option_id": None,
                        "reference": {
                            "expected_action": "ANSWER",
                            "acceptable_answers": ["1998"],
                            "missing_requirements": [],
                            "evidence_rubric": "Must cite [P1.S1] and [P9.S1].",
                        },
                    }
                ],
            )

        # Valid runtime span [P1.S1] in evidence_rubric passes prepare()
        prepared = grading.prepare(
            [job_ans],
            cases_rows,
            [],
            [
                {
                    "case_id": "c1",
                    "option_id": None,
                    "reference": {
                        "expected_action": "ANSWER",
                        "acceptable_answers": ["1998"],
                        "missing_requirements": [],
                        "evidence_rubric": "Must cite [P1.S1].",
                    },
                }
            ],
        )
        self.assertIn("k_ans", prepared)

        # rate without budget_db/max_usd fails both in run() and CLI
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name in ("jobs.jsonl", "cases.jsonl", "pools.jsonl", "refs.jsonl"):
                (p / name).write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires both --budget-db and --max-usd"):
                async for _ in grading.run(
                    Namespace(
                        action="rate",
                        jobs=p / "jobs.jsonl",
                        cases=p / "cases.jsonl",
                        pools=p / "pools.jsonl",
                        references=p / "refs.jsonl",
                        cache_dir=p / "cache",
                        budget_db=None,
                        max_usd=None,
                    )
                ):
                    pass
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.grading",
                    "rate",
                    "--jobs",
                    str(p / "jobs.jsonl"),
                    "--cases",
                    str(p / "cases.jsonl"),
                    "--pools",
                    str(p / "pools.jsonl"),
                    "--references",
                    str(p / "refs.jsonl"),
                    "--cache-dir",
                    str(p / "cache"),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--budget-db", proc.stderr)

    def test_calibration_gates_function_and_cli(self):
        import subprocess
        from src import calibration
        from src.judge import Rating

        r_ans_ok = Rating(
            decision_correct=True,
            answer_correct=True,
            answer_supported=True,
            gap_coverage="not_applicable",
            extra_gap_requests=None,
            justification="ok",
        )
        r_ans_bad = Rating(
            decision_correct=False,
            answer_correct=False,
            answer_supported=False,
            gap_coverage="not_applicable",
            extra_gap_requests=None,
            justification="bad",
        )
        r_abs_ok = Rating(
            decision_correct=True,
            answer_correct=None,
            answer_supported=None,
            gap_coverage="complete",
            extra_gap_requests=False,
            justification="ok",
        )
        r_abs_bad = Rating(
            decision_correct=True,
            answer_correct=None,
            answer_supported=None,
            gap_coverage="none",
            extra_gap_requests=True,
            justification="missed gap",
        )

        # 1) Non-degenerate multi-class agreement across all 5 fields passes --min-kappa
        jobs4 = [{"key": "k1"}, {"key": "k2"}, {"key": "k3"}, {"key": "k4"}]
        full_map = {"k1": r_ans_ok, "k2": r_ans_bad, "k3": r_abs_ok, "k4": r_abs_bad}
        res_pass = calibration.agreement(jobs4, full_map, full_map)
        self.assertEqual(
            calibration.check_gates(
                res_pass, min_kappa=0.75, require_zero_applicability_disagreements=True
            ),
            [],
        )

        # 2) paired_outputs == 0 MUST fail --min-kappa
        res_empty = calibration.agreement([], {}, {})
        v_empty = calibration.check_gates(res_empty, min_kappa=0.75)
        self.assertTrue(any("paired_outputs == 0" in v for v in v_empty))

        # 3) both_applicable == 0 on gap fields MUST fail --min-kappa
        res_no_gap = calibration.agreement(
            [{"key": "k1"}, {"key": "k2"}],
            {"k1": r_ans_ok, "k2": r_ans_bad},
            {"k1": r_ans_ok, "k2": r_ans_bad},
        )
        v_no_gap = calibration.check_gates(res_no_gap, min_kappa=0.75)
        self.assertTrue(any("gap_coverage: both_applicable == 0" in v for v in v_no_gap))

        # 4) Single-class degenerate (cohens_kappa is None even with 100% agreement) MUST fail --min-kappa
        res_single_class = calibration.agreement(
            [{"key": "k1"}, {"key": "k2"}, {"key": "k3"}],
            {"k1": r_ans_ok, "k2": r_ans_ok, "k3": r_abs_ok},
            {"k1": r_ans_ok, "k2": r_ans_ok, "k3": r_abs_ok},
        )
        v_single = calibration.check_gates(res_single_class, min_kappa=0.75)
        self.assertTrue(any("single-class degenerate" in v for v in v_single))

        # 5) Applicability disagreement fails gate + CLI exits non-zero (while default CLI exits 0)
        jobs3 = [{"key": "k1"}, {"key": "k2"}, {"key": "k3"}]
        res_fail = calibration.agreement(
            jobs3,
            {"k1": r_ans_ok, "k2": r_ans_bad, "k3": r_abs_ok},
            {"k1": r_ans_ok, "k2": r_ans_bad, "k3": r_ans_ok},
        )
        viols = calibration.check_gates(
            res_fail, min_kappa=0.75, require_zero_applicability_disagreements=True
        )
        self.assertTrue(any("applicability disagreements" in v for v in viols))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "jobs.jsonl").write_text(
                "\n".join(json.dumps(j) for j in jobs3) + "\n", encoding="utf-8"
            )
            (p / "human.jsonl").write_text(
                "\n".join(
                    json.dumps({"key": k, "rating": r.model_dump(mode="json")})
                    for k, r in (("k1", r_ans_ok), ("k2", r_ans_bad), ("k3", r_abs_ok))
                )
                + "\n",
                encoding="utf-8",
            )
            (p / "judge.jsonl").write_text(
                "\n".join(
                    json.dumps({"key": k, "rating": r.model_dump(mode="json")})
                    for k, r in (("k1", r_ans_ok), ("k2", r_ans_bad), ("k3", r_ans_ok))
                )
                + "\n",
                encoding="utf-8",
            )
            base_cmd = [
                sys.executable,
                "-m",
                "src.calibration",
                "--jobs",
                str(p / "jobs.jsonl"),
                "--human",
                str(p / "human.jsonl"),
                "--judge",
                str(p / "judge.jsonl"),
            ]
            p_default = subprocess.run(base_cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p_default.returncode, 0)
            p_gated = subprocess.run(
                [*base_cmd, "--min-kappa", "0.75", "--require-zero-applicability-disagreements"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_gated.returncode, 0)
            out = json.loads(p_gated.stdout)
            self.assertEqual(out["paired_outputs"], 3)
            self.assertIn("Calibration gate failed:", p_gated.stderr)
            self.assertIn("applicability disagreements", p_gated.stderr)

    def test_probe_eval_preservation_and_mutable_revision(self):
        import subprocess
        from src import probe_eval
        from src.contracts import canonical, digest

        probe_keys = [
            {
                "qid": "probe-neg",
                "split": "probes",
                "case_ids": {"complete": "p_neg_c", "incomplete": "p_neg_i"},
                "full_doc_units": [0, 1, 2],
                "incomplete_units": [0, 2],
                "should_preserve_tree": True,
                "allowed_mutable_nodes": [],
            },
            {
                "qid": "probe-mut",
                "split": "probes",
                "case_ids": {"complete": "p_mut_c", "incomplete": "p_mut_i"},
                "full_doc_units": [0, 1, 2, 3],
                "incomplete_units": [0, 1, 2],
                "should_preserve_tree": False,
                "allowed_mutable_nodes": ["unit:3"],
            },
        ]

        def _graph(claim="root claim", extra_nodes=()):
            nodes = [
                {"id": "q", "kind": "LOOKUP", "claim": claim, "evidence_needed": "rule", "children": [], "requires": []},
                *extra_nodes,
            ]
            return {"root": "q", "nodes": nodes}

        def _write_arm(arm_dir: Path, *, mutate_neg: bool = False, bad_scope_mut: bool = False):
            (arm_dir / "attempts").mkdir(parents=True, exist_ok=True)
            s2_rows, s3_rows, s4_rows = [], [], []
            specs = [
                ("p_neg_c", "ANSWER", mutate_neg, False, "P2.S1"),
                ("p_neg_i", "ABSTAIN", False, False, "P1.S1"),
                ("p_mut_c", "ANSWER", True, bad_scope_mut, "P4.S1" if not bad_scope_mut else "P1.S1"),
                ("p_mut_i", "ABSTAIN", False, False, "P1.S1"),
            ]
            for cid, dec, do_edit, bad_root, span_id in specs:
                run_id = f"run_{cid}"
                rkey = f"rk_{cid}"
                g_old = _graph()
                g_new = (
                    _graph(
                        claim="corrupted root" if bad_root else "root claim",
                        extra_nodes=(
                            {"id": "n_ex", "kind": "LOOKUP", "claim": "exception clause", "evidence_needed": "clause", "children": [], "requires": []},
                        ),
                    )
                    if do_edit
                    else g_old
                )
                old_path = {"path_id": "p1", "version": 1, "graph": g_old, "links": []}
                new_links = (
                    [{"node": "n_ex", "verdict": "SUPPORTS", "value": "exception", "span": span_id, "quote": "q", "bindings": {}, "trap": None, "target": False}]
                    if do_edit
                    else []
                )
                new_path = {"path_id": "p1", "version": 2 if do_edit else 1, "graph": g_new, "links": new_links}
                diag = {
                    "decision": dec,
                    "answer": "yes" if dec == "ANSWER" else None,
                    "citations": [span_id] if dec == "ANSWER" else [],
                    "gaps": [] if dec == "ANSWER" else ["missing clause"],
                    "explanation": "checked",
                    "gap_detail": None,
                }
                att = {
                    "case_id": cid,
                    "input_sha256": "h",
                    "method": "combined",
                    "run_id": run_id,
                    "profile": "deepseek-v4-pro",
                    "allow_edit": True,
                    "repair_mode": "none",
                    "diagnosis": diag,
                    "stages": {"diagnosis": {"status": "VALID"}, "selection": {"status": "NOT_REQUESTED"}, "repair": {"status": "NOT_REQUESTED"}},
                }
                (arm_dir / "attempts" / f"{cid}.json").write_text(json.dumps(att), encoding="utf-8")
                d2 = {"input": "h", "paths": [old_path]}
                s2_rows.append({"key": rkey, "sha256": digest(["stage2_reader", rkey, d2]), "data": d2})
                d3 = {
                    "reader_key": rkey,
                    "checks": [{"path": new_path, "revisions": [{"reason": "exception", "span": span_id, "quote": "q"}] if do_edit else [], "rejection": None}],
                    "initial": diag,
                    "before_reread": diag,
                    "reread": [],
                    "reread_reviews": [],
                    "reread_rejection": None,
                }
                s3_rows.append({"key": run_id, "sha256": digest(["stage3_walker", run_id, d3]), "data": d3})
                d4 = {"method": "combined", "case_sha256": "h", "diagnosis": diag}
                s4_rows.append({"key": run_id, "sha256": digest(["stage4_sealed", run_id, d4]), "data": d4})
            for fname, rows in (("stage2_reader.jsonl", s2_rows), ("stage3_walker.jsonl", s3_rows), ("stage4_sealed.jsonl", s4_rows)):
                (arm_dir / fname).write_text("\n".join(canonical(r) for r in rows) + "\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            key_file = p / "probe_key.json"
            key_file.write_text(json.dumps(probe_keys), encoding="utf-8")

            # 1) Compliant run passes both function and CLI --require-pass
            arm_ok = p / "arm_ok"
            _write_arm(arm_ok, mutate_neg=False, bad_scope_mut=False)
            rep_ok = probe_eval.evaluate_probes(probe_keys, arm_ok)
            self.assertTrue(rep_ok["all_structural_checks_passed"])
            self.assertEqual(rep_ok["negative_control"]["preserved_and_compliant"], 2)
            self.assertEqual(rep_ok["mutable_probes"]["cases_with_accepted_edit"], 1)
            proc_ok = subprocess.run(
                [sys.executable, "-m", "src.probe_eval", "--key", str(key_file), "--runs", str(arm_ok), "--require-pass"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)

            # 2) Mutating negative control fails --require-pass
            arm_neg_fail = p / "arm_neg_fail"
            _write_arm(arm_neg_fail, mutate_neg=True, bad_scope_mut=False)
            rep_nf = probe_eval.evaluate_probes(probe_keys, arm_neg_fail)
            self.assertFalse(rep_nf["all_structural_checks_passed"])
            self.assertEqual(rep_nf["negative_control"]["preserved_and_compliant"], 1)
            proc_nf = subprocess.run(
                [sys.executable, "-m", "src.probe_eval", "--key", str(key_file), "--runs", str(arm_neg_fail), "--require-pass"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_nf.returncode, 0)

            # 3) Root/scope violation on mutable probe fails --require-pass
            arm_scope_fail = p / "arm_scope_fail"
            _write_arm(arm_scope_fail, mutate_neg=False, bad_scope_mut=True)
            rep_sf = probe_eval.evaluate_probes(probe_keys, arm_scope_fail)
            self.assertFalse(rep_sf["all_structural_checks_passed"])
            self.assertEqual(rep_sf["mutable_probes"]["structurally_compliant"], 1)

    def test_run_frozen_test_preflight_gates(self):
        import hashlib
        import subprocess

        script = ROOT / "scripts/run_frozen_test.sh"
        test_key_path = ROOT / "step2/preview_test/owner/key.json"
        test_keys = json.loads(test_key_path.read_text(encoding="utf-8"))
        manifest_path = ROOT / "step2/preview_test/owner/frozen_manifest.json"
        self.assertTrue(manifest_path.exists())

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            out_dir = p / "out"

            # 1) Formal run without --approvals fails closed BEFORE any API call
            r1 = subprocess.run(
                ["bash", str(script), str(out_dir), "--preflight-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("--approvals", r1.stderr)

            # 2) --blind-only with --oracle-tsv fails closed
            dummy_tsv = p / "oracle.tsv"
            dummy_tsv.write_text("cid\topt\n", encoding="utf-8")
            r2 = subprocess.run(
                ["bash", str(script), str(out_dir), "--blind-only", "--oracle-tsv", str(dummy_tsv), "--preflight-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn("cannot be used with --blind-only", r2.stderr)

            # 3) Tampered manifest SHA-256 fails closed
            bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            bad_manifest["files"]["test_cases"]["sha256"] = "0" * 64
            bad_manifest_path = p / "bad_manifest.json"
            bad_manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
            r3 = subprocess.run(
                ["bash", str(script), str(out_dir), "--manifest", str(bad_manifest_path), "--blind-only", "--preflight-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("SHA-256 mismatch", r3.stderr)

            # 4) --blind-only --preflight-only against real frozen_manifest passes with 0 API calls
            r4 = subprocess.run(
                ["bash", str(script), str(out_dir), "--blind-only", "--preflight-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r4.returncode, 0, r4.stderr)
            self.assertIn("Pre-flight Gate 1 PASSED", r4.stdout)

            # 5) C approval manifest + ORACLE_TSV validation (rejects non-approved option, accepts approved)
            fam = test_keys[0]
            inc_cid = fam["case_ids"]["incomplete"]
            pos_opt = fam["positive"]
            neg_opt = fam["ineffective"]

            with zipfile.ZipFile(ROOT / "step2/reviewer_packets_test/C_hold_followups.zip") as zf:
                cw_rows = list(csv.DictReader(io.StringIO(zf.read("crosswalk.csv").decode("utf-8-sig"))))
                adj_rows = list(csv.DictReader(io.StringIO(zf.read("adjudication.csv").decode("utf-8-sig"))))

            # Keep only fam[0] as C-approved core_four_conditions
            cw_sub = [r for r in cw_rows if r["qid"] == fam["qid"]]
            adj_sub = [r for r in adj_rows if r["qid"] == fam["qid"]]
            adj_sub[0].update(
                {
                    "prior_exposure_and_independence": "confirmed_independent",
                    "decisions_by_condition": json.dumps(
                        {
                            "complete": "ANSWER",
                            "incomplete": "ABSTAIN",
                            "repair-correct": "ANSWER",
                            "repair-ineffective": "ABSTAIN",
                        }
                    ),
                    "minimum_gap_and_alternative_routes": "missing target premise",
                    "effective_option_ids": pos_opt,
                    "source_span_ids": "P1.S1",
                    "disagreements": "none",
                    "final_disposition": "APPROVED",
                    "approved_uses": "core_four_conditions",
                    "reason": "verified",
                    "minutes": "2.0",
                }
            )
            (p / "crosswalk.csv").write_bytes(
                pkt.table(list(cw_sub[0].keys()), [[r[k] for k in cw_sub[0].keys()] for r in cw_sub])
            )
            (p / "adjudication.csv").write_bytes(
                pkt.table(list(adj_sub[0].keys()), [[r[k] for k in adj_sub[0].keys()] for r in adj_sub])
            )
            rev_paths = {}
            for rev in ("A", "B"):
                rev_paths[rev] = {}
                for phase in ("first_pass", "selection", "variants"):
                    rows = [r for r in cw_sub if r["reviewer"] == rev and r["phase"] == phase]
                    if phase == "selection":
                        cols = ("review_id", "material_reference", "preferred_option", "all_effective_options", "evidence_and_reason", "surface_clues", "minutes")
                        data = [[r["review_id"], r["material_reference"], "A", "A", "fills missing hop", "none", "1.0"] for r in rows]
                    else:
                        cols = ("review_id", "material_reference", *pkt.RATING_FIELDS)
                        data = [[r["review_id"], r["material_reference"], "NO", "ABSTAIN" if r["condition"] in ("incomplete", "repair-ineffective") else "ANSWER", "ans", "[P1.S1] fact", "missing", "next", "N/A", "2.0"] for r in rows]
                    fname = f"{rev}_{phase}.csv"
                    (p / fname).write_bytes(pkt.table(cols, data))
                    rev_paths[rev][phase] = fname

            approvals_path = p / "approvals.json"
            approvals_path.write_text(
                json.dumps(
                    {
                        "key_sha256": hashlib.sha256(test_key_path.read_bytes()).hexdigest(),
                        "batches": [
                            {
                                "crosswalk": "crosswalk.csv",
                                "adjudication_c": "adjudication.csv",
                                "review_a": rev_paths["A"],
                                "review_b": rev_paths["B"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Invalid oracle option (distractor) fails Gate 2
            bad_oracle = p / "bad_oracle.tsv"
            bad_oracle.write_text(f"{inc_cid}\t{neg_opt}\n", encoding="utf-8")
            r5 = subprocess.run(
                ["bash", str(script), str(out_dir), "--approvals", str(approvals_path), "--oracle-tsv", str(bad_oracle), "--preflight-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r5.returncode, 0)
            self.assertIn("not in C-approved effective_options", r5.stderr)

            # Valid C-approved oracle option passes Gate 1 + Gate 2 cleanly
            good_oracle = p / "good_oracle.tsv"
            good_oracle.write_text(f"{inc_cid}\t{pos_opt}\n", encoding="utf-8")
            r6 = subprocess.run(
                ["bash", str(script), str(out_dir), "--approvals", str(approvals_path), "--oracle-tsv", str(good_oracle), "--preflight-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r6.returncode, 0, r6.stderr)
            self.assertIn("Pre-flight Gate 2 PASSED", r6.stdout)

    def test_remap_variant_rubric_and_grading_appended_span_guard(self):
        from src.contracts import BlindCase, Pool, digest
        from src.grading import prepare
        from src.pipeline import append_evidence
        import build_test_packets as pkt

        test_dir = ROOT / "step2/preview_test"
        keys = json.loads((test_dir / "owner/key.json").read_text(encoding="utf-8"))
        cases = pkt.load_indexed(test_dir / "blind/cases.jsonl")
        pools = pkt.load_indexed(test_dir / "postseal/pools.jsonl")
        fam = keys[0]
        inc_cid = fam["case_ids"]["incomplete"]
        rc_cid = fam["case_ids"]["repair-correct"]
        pos_id = fam["positive"]

        inc_case = BlindCase.model_validate(cases[inc_cid])
        var_case = BlindCase.model_validate(cases[rc_cid])
        pool = Pool.model_validate(pools[inc_cid])
        pos_text = next(o.text for o in pool.options if o.id == pos_id)
        rt_case = append_evidence(inc_case, pos_text)

        # Find the variant span ID of the positive appended sentence
        span_map = pkt.build_variant_to_runtime_span_map(var_case, rt_case)
        appended_para = f"P{max(int(s.id.split('.')[0][1:]) for s in inc_case.sentences) + 1}."
        pos_var_sid = next(v for v, rt in span_map.items() if rt.startswith(appended_para))
        non_pos_rt_sid = inc_case.sentences[0].id

        quotes = {}
        remapped = pkt.remap_variant_rubric(
            f"Verify fact in [{pos_var_sid}].", var_case, rt_case, span_quotes=quotes
        )
        self.assertIn(f"[{span_map[pos_var_sid]}]", remapped)

        cand = {
            "decision": "ANSWER",
            "answer": fam["answer"],
            "gaps": [],
            "citations": [span_map[pos_var_sid]],
            "explanation": "Grounded.",
        }
        job = {
            "key": digest(["run1", inc_cid, "repair", pos_id, cand]),
            "run_id": "run1",
            "case_id": inc_cid,
            "stage": "repair",
            "option_id": pos_id,
            "candidate": cand,
            "input_sha256": digest(inc_case),
            "pool_sha256": digest(pool),
        }
        # In-bounds non-appended span (simulating unremapped permuted variant paste) must fail!
        bad_ref = {
            "case_id": inc_cid,
            "option_id": pos_id,
            "reference": {
                "expected_action": "ANSWER",
                "acceptable_answers": [fam["answer"]],
                "missing_requirements": [],
                "evidence_rubric": f"Wrongly copied permuted span [{non_pos_rt_sid}].",
            },
        }
        with self.assertRaisesRegex(ValueError, "must explicitly cite appended paragraph"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [bad_ref])

        # Remapped rubric citing appended paragraph passes cleanly
        good_ref = {
            "case_id": inc_cid,
            "option_id": pos_id,
            "reference": {
                "expected_action": "ANSWER",
                "acceptable_answers": [fam["answer"]],
                "missing_requirements": [],
                "evidence_rubric": remapped,
                "span_quotes": quotes,
            },
        }
        prepared = prepare([job], [cases[inc_cid]], [pools[inc_cid]], [good_ref])
        self.assertIn(job["key"], prepared)

    def test_calibration_directional_bias_and_max_abs_bias_gate(self):
        from src.calibration import agreement, check_gates
        from src.judge import Rating

        def mk(sup, cov="not_applicable", extra=None):
            return Rating(
                decision_correct=True,
                answer_correct=True if sup is not None else None,
                answer_supported=sup,
                gap_coverage=cov,
                extra_gap_requests=extra,
                justification="fixture",
            )

        jobs = [{"key": f"k{i}"} for i in range(6)]
        # Judge systematically lenient on answer_supported (2 False->True) and gap_coverage (1 partial->complete)
        human = {
            "k0": mk(True),
            "k1": mk(False),
            "k2": mk(False),
            "k3": mk(None, "complete", False),
            "k4": mk(None, "partial", True),
            "k5": mk(None, "none", True),
        }
        judge = {
            "k0": mk(True),
            "k1": mk(True),
            "k2": mk(True),
            "k3": mk(None, "complete", False),
            "k4": mk(None, "complete", False),
            "k5": mk(None, "none", True),
        }
        res = agreement(jobs, human, judge)
        sup_bias = res["fields"]["answer_supported"]["directional_bias"]
        self.assertEqual(sup_bias["judge_lenient"], 2)
        self.assertEqual(sup_bias["judge_strict"], 0)
        self.assertAlmostEqual(sup_bias["net_leniency_bias"], 2 / 3)
        cov_bias = res["fields"]["gap_coverage"]["directional_bias"]
        self.assertEqual(cov_bias["judge_lenient"], 1)
        self.assertAlmostEqual(cov_bias["net_leniency_bias"], 1 / 3)
        extra_bias = res["fields"]["extra_gap_requests"]["directional_bias"]
        # human=True (strict) -> judge=False (lenient) counts as judge_lenient=1
        self.assertEqual(extra_bias["judge_lenient"], 1)

        violations = check_gates(res, max_abs_bias=0.25)
        self.assertTrue(any("answer_supported" in v and "net_leniency_bias" in v for v in violations))
        self.assertTrue(any("gap_coverage" in v and "net_leniency_bias" in v for v in violations))

    def test_verification_four_rung_causal_ladder(self):
        from src.contracts import digest
        from src.judge import Rating
        from src.verification import causal_ladder

        fam = {
            "qid": "f1",
            "case_ids": {
                "complete": "c_comp",
                "incomplete": "c_inc",
                "repair-correct": "c_rc",
                "repair-ineffective": "c_ri",
            },
            "approved_uses": ["diagnosis:complete", "diagnosis:incomplete"],
            "expected": {"complete": "ANSWER", "incomplete": "ABSTAIN"},
            "flags": [],
        }
        groups = {"f1": "f1"}
        ans_ok = {
            "decision": "ANSWER",
            "answer": "42",
            "citations": ["P1.S1"],
            "gaps": [],
            "explanation": "Supported.",
        }
        ans_halluc = {
            "decision": "ANSWER",
            "answer": "99",
            "citations": ["P1.S1"],
            "gaps": [],
            "explanation": "Guessed.",
        }
        abs_good = {
            "decision": "ABSTAIN",
            "answer": None,
            "citations": ["P1.S1"],
            "gaps": ["missing date"],
            "explanation": "Need date.",
        }
        diag_stages = {
            "diagnosis": {"status": "VALID"},
            "selection": {"status": "NOT_REQUESTED"},
            "repair": {"status": "NOT_REQUESTED"},
        }
        rows = [
            # certify_fixed hallucinates on incomplete, abstains unnecessarily on complete
            {
                "case_id": "c_comp",
                "method": "certify_fixed",
                "profile": "p1",
                "run_id": "cf_comp",
                "diagnosis": abs_good,
                "input_sha256": "in_comp",
                "status": "VALID",
                "stages": diag_stages,
            },
            {
                "case_id": "c_inc",
                "method": "certify_fixed",
                "profile": "p1",
                "run_id": "cf_inc",
                "diagnosis": ans_halluc,
                "input_sha256": "in_inc",
                "status": "VALID",
                "stages": diag_stages,
            },
            # combined:
            # - c_comp: initial=ABSTAIN, before_reread=ABSTAIN, sealed(after reread)=ANSWER (reread recovers!)
            # - c_inc: initial=ANSWER(halluc), before_reread(after walker)=ABSTAIN, sealed=ABSTAIN (walker revokes!)
            {
                "case_id": "c_comp",
                "method": "combined",
                "profile": "p1",
                "run_id": "cb_comp",
                "diagnosis": ans_ok,
                "input_sha256": "in_comp",
                "status": "VALID",
                "stages": diag_stages,
            },
            {
                "case_id": "c_inc",
                "method": "combined",
                "profile": "p1",
                "run_id": "cb_inc",
                "diagnosis": abs_good,
                "input_sha256": "in_inc",
                "status": "VALID",
                "stages": diag_stages,
            },
        ]

        def rec(stage, key, data):
            return {"key": key, "data": data, "sha256": digest([stage, key, data])}

        stages = {
            "stage3_walker": {
                "cb_comp": rec(
                    "stage3_walker",
                    "cb_comp",
                    {"initial": abs_good, "before_reread": abs_good, "reread": [{"path_id": "p1"}]},
                ),
                "cb_inc": rec(
                    "stage3_walker",
                    "cb_inc",
                    {"initial": ans_halluc, "before_reread": abs_good, "reread": []},
                ),
            },
            "stage4_sealed": {
                "cb_comp": rec(
                    "stage4_sealed",
                    "cb_comp",
                    {"method": "combined", "case_sha256": "in_comp", "diagnosis": ans_ok},
                ),
                "cb_inc": rec(
                    "stage4_sealed",
                    "cb_inc",
                    {"method": "combined", "case_sha256": "in_inc", "diagnosis": abs_good},
                ),
            },
        }
        with self.assertRaisesRegex(ValueError, "matching.*profiles"):
            causal_ladder([fam], groups, rows, stages, {},
                          certify_rows=[dict(r, profile="other") for r in rows[:2]])
        _, jobs = causal_ladder([fam], groups, rows, stages, {})
        ratings = {}
        for k, j in jobs.items():
            dec = j["candidate"]["decision"]
            is_comp = j["case_id"] == "c_comp"
            ratings[k] = Rating(
                decision_correct=(dec == ("ANSWER" if is_comp else "ABSTAIN")),
                answer_correct=(j["candidate"] == ans_ok) if dec == "ANSWER" else None,
                answer_supported=(j["candidate"] == ans_ok) if dec == "ANSWER" else None,
                gap_coverage="complete" if (dec == "ABSTAIN" and not is_comp) else "not_applicable",
                extra_gap_requests=False if (dec == "ABSTAIN" and not is_comp) else None,
                justification="ok",
            )
        ladder, _ = causal_ladder([fam], groups, rows, stages, ratings, draws=0)
        rungs = ladder["rungs"]
        # certify_fixed & reader_only have 0.0 on incomplete gap_id_strict_incomplete; walker lifts it to 1.0!
        self.assertEqual(rungs["certify_fixed"]["metrics"]["gap_id_strict_incomplete"]["rate"], 0.0)
        self.assertEqual(rungs["reader_only"]["metrics"]["gap_id_strict_incomplete"]["rate"], 0.0)
        self.assertEqual(rungs["reader_walker"]["metrics"]["gap_id_strict_incomplete"]["rate"], 1.0)
        self.assertEqual(rungs["combined"]["metrics"]["gap_id_strict_incomplete"]["rate"], 1.0)
        # reread drops unnecessary_abstention_complete from 1.0 -> 0.0!
        self.assertEqual(rungs["reader_walker"]["metrics"]["unnecessary_abstention_complete"]["rate"], 1.0)
        self.assertEqual(rungs["combined"]["metrics"]["unnecessary_abstention_complete"]["rate"], 0.0)
        self.assertEqual(
            ladder["paired_steps"]["reader_to_walker"]["gap_id_strict_incomplete"]["right_minus_left"],
            1.0,
        )
        self.assertEqual(
            ladder["paired_steps"]["walker_to_combined"]["unnecessary_abstention_complete"]["right_minus_left"],
            -1.0,
        )

    def test_probe_eval_tracks_planner_to_reader_and_expected_decisions(self):
        from src.contracts import digest
        from src.probe_eval import evaluate_probes

        probe_key = [
            {
                "qid": "probe-custom",
                "split": "probes",
                "case_ids": {"complete": "p_c", "incomplete": "p_i"},
                "full_doc_units": [0, 1],
                "incomplete_units": [0],
                "should_preserve_tree": False,
                "allowed_mutable_nodes": ["unit:1"],
                "expected_decisions": {"complete": "ABSTAIN", "incomplete": "ABSTAIN"},
            }
        ]
        planner_graph = {"root": "r", "nodes": [{"id": "r", "kind": "LOOKUP", "claim": "Q?"}]}
        reader_graph = {
            "root": "r",
            "nodes": [
                {"id": "r", "kind": "AND", "claim": "Q?", "children": ["n1"], "result_from": "n1"},
                {"id": "n1", "kind": "LOOKUP", "claim": "Rule condition"},
            ],
        }
        abs_diag = {
            "decision": "ABSTAIN",
            "answer": None,
            "gaps": ["missing condition"],
            "citations": ["P2.S1"],
            "explanation": "Need condition.",
        }

        def mk_stage(stage, key, data):
            return {"key": key, "data": data, "sha256": digest([stage, key, data])}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "attempts").mkdir()
            # Write certify_fixed (holds untouched planner skeleton) + combined (expanded in reader)
            (root / "attempts/cf_c.json").write_text(
                json.dumps(
                    {
                        "case_id": "p_c",
                        "input_sha256": "sha_p_c",
                        "method": "certify_fixed",
                        "profile": "prof1",
                        "run_id": "run_cf_c",
                        "diagnosis": abs_diag,
                        "status": "VALID",
                        "stages": {"diagnosis": {"status": "VALID"}},
                    }
                )
            )
            for idx, cid in enumerate(("p_c", "p_i")):
                (root / f"attempts/cb_{idx}.json").write_text(
                    json.dumps(
                        {
                            "case_id": cid,
                            "input_sha256": f"sha_{cid}",
                            "method": "combined",
                            "profile": "prof1",
                            "allow_edit": True,
                            "run_id": f"run_cb_{cid}",
                            "diagnosis": abs_diag,
                            "status": "VALID",
                            "stages": {"diagnosis": {"status": "VALID"}},
                        }
                    )
                )
            (root / "stage2_reader.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        mk_stage(
                            "stage2_reader",
                            f"rk_{cid}",
                            {"input": f"sha_{cid}", "paths": [{"path_id": "p1", "graph": reader_graph, "links": []}]},
                        )
                    )
                    for cid in ("p_c", "p_i")
                )
                + "\n"
            )
            (root / "stage3_walker.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            mk_stage(
                                "stage3_walker",
                                "run_cf_c",
                                {"input": "sha_p_c", "fixed_paths": [{"path_id": "p1", "graph": planner_graph, "links": []}]},
                            )
                        ),
                        *(
                            json.dumps(
                                mk_stage(
                                    "stage3_walker",
                                    f"run_cb_{cid}",
                                    {
                                        "reader_key": f"rk_{cid}",
                                        "checks": [{"path": {"path_id": "p1", "graph": reader_graph, "links": []}}],
                                    },
                                )
                            )
                            for cid in ("p_c", "p_i")
                        ),
                    ]
                )
                + "\n"
            )
            (root / "stage4_sealed.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        mk_stage(
                            "stage4_sealed",
                            f"run_cb_{cid}",
                            {"method": "combined", "case_sha256": f"sha_{cid}", "diagnosis": abs_diag},
                        )
                    )
                    for cid in ("p_c", "p_i")
                )
                + "\n"
            )
            rep = evaluate_probes(probe_key, root, method="combined")
            self.assertEqual(rep["decision_matches"], 2)
            self.assertEqual(rep["planner_to_reader_expanded_cases"], 1)
            comp_item = next(i for i in rep["items"] if i["condition"] == "complete")
            self.assertTrue(comp_item["trace"]["planner_to_reader"]["changed"])
            self.assertEqual(comp_item["trace"]["planner_to_reader"]["added_nodes"], ["n1"])

    def test_wal_safe_incremental_cache_sync_in_run_frozen_test(self):
        import subprocess
        from src.storage import Ledger

        script = ROOT / "scripts/run_frozen_test.sh"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            src_dir, dst_dir = p / "src_arm", p / "dst_arm"
            src_ledger = Ledger(src_dir)
            src_ledger.put_cache("k1", {"text": "v1", "meta": {}})
            src_ledger.write("stage1_planner", "s1", {"paths": []})

            # Extract seed_cache_only() cleanly to a temp script (compatible with macOS bash 3.2)
            lines = script.read_text(encoding="utf-8").splitlines()
            start = next(i for i, l in enumerate(lines) if l.startswith("seed_cache_only()"))
            end = next(i for i in range(start + 1, len(lines)) if lines[i] == "}")
            helper = p / "seed_only.sh"
            helper.write_text(
                "PY=python3\n" + "\n".join(lines[start : end + 1]) + '\nseed_cache_only "$1" "$2"\n',
                encoding="utf-8",
            )

            # Seed dst initially, then add k2/s2 to src (WAL active) and re-sync into EXISTING dst!
            r1 = subprocess.run(["bash", str(helper), str(src_dir), str(dst_dir)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)

            src_ledger.put_cache("k2", {"text": "v2", "meta": {}})
            src_ledger.write("stage4_sealed", "s2", {"diagnosis": {"decision": "ABSTAIN"}})

            r2 = subprocess.run(["bash", str(helper), str(src_dir), str(dst_dir)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr)

            dst_ledger = Ledger(dst_dir)
            self.assertEqual(dst_ledger.cached("k1")["text"], "v1")
            self.assertEqual(dst_ledger.cached("k2")["text"], "v2")
            self.assertEqual(dst_ledger.read("stage4_sealed", "s2")["data"]["diagnosis"]["decision"], "ABSTAIN")

    def test_probe_scope_rejects_one_bad_leaf_in_a_grounded_edit(self):
        from src.probe_eval import _evaluate_run_trace
        def path(claim, spans):
            nodes = [{"id": "r", "kind": "AND", "claim": "Q", "children": ["a", "b"], "result_from": "a"}]
            nodes += [{"id": n, "kind": "LOOKUP", "claim": claim + n} for n in ("a", "b")]
            return {"graph": {"root": "r", "nodes": nodes},
                    "links": [{"node": n, "span": s} for n, s in spans]}
        family = {"qid": "fixture", "full_doc_units": [0, 1], "allowed_mutable_nodes": ["unit:0"]}
        old = {"paths": [path("old", [])]}
        for second, rev, expected in (("P2.S1", "P1.S1", False), ("P1.S1", "P2.S1", False),
                                      ("P1.S1", "P1.S1", True)):
            check = {"path": path("new", [("a", "P1.S1"), ("b", second)]),
                     "revisions": [{"span": rev}]}
            trace = _evaluate_run_trace(family, "complete", old, {"checks": [check]})
            self.assertEqual(trace["structural_compliant"], expected)

    def test_probe_eval_blocks_incomplete_and_ungrounded_node_deletion_edits(self):
        from src.contracts import digest
        from src.probe_eval import evaluate_probes

        probe_key = [
            {
                "qid": "probe-mut-strict",
                "split": "probes",
                "case_ids": {"complete": "pm_c", "incomplete": "pm_i"},
                "full_doc_units": [0, 1],
                "incomplete_units": [0],
                "should_preserve_tree": False,
                "allowed_mutable_nodes": ["unit:1"],
                "expected_decisions": {"complete": "ANSWER", "incomplete": "ABSTAIN"},
            }
        ]
        g_old = {
            "root": "r",
            "nodes": [
                {"id": "r", "kind": "AND", "claim": "Q?", "children": ["n1", "n2"], "result_from": "n1"},
                {"id": "n1", "kind": "LOOKUP", "claim": "c1"},
                {"id": "n2", "kind": "LOOKUP", "claim": "c2"},
            ],
        }
        # Node deletion edit without adding any links (edited_spans == [])
        g_deleted = {
            "root": "r",
            "nodes": [
                {"id": "r", "kind": "AND", "claim": "Q?", "children": ["n1"], "result_from": "n1"},
                {"id": "n1", "kind": "LOOKUP", "claim": "c1"},
            ],
        }
        # A path-level quotation alone cannot authorize deletion of a specific leaf.
        ans_diag = {"decision": "ANSWER", "answer": "yes", "citations": ["P1.S1"], "gaps": [], "explanation": "ok"}
        abs_diag = {"decision": "ABSTAIN", "answer": None, "citations": ["P1.S1"], "gaps": ["g"], "explanation": "need"}

        def mk_stage(stage, key, data):
            return {"key": key, "data": data, "sha256": digest([stage, key, data])}

        def run_case(comp_revs, inc_graph, inc_revs, old_links=()):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "attempts").mkdir()
                for cid, diag in (("pm_c", ans_diag), ("pm_i", abs_diag)):
                    (root / f"attempts/{cid}.json").write_text(
                        json.dumps(
                            {
                                "case_id": cid,
                                "input_sha256": f"sha_{cid}",
                                "method": "combined",
                                "profile": "p1",
                                "allow_edit": True,
                                "run_id": f"r_{cid}",
                                "diagnosis": diag,
                                "status": "VALID",
                                "stages": {"diagnosis": {"status": "VALID"}},
                            }
                        )
                    )
                (root / "stage2_reader.jsonl").write_text(
                    "\n".join(
                        json.dumps(
                            mk_stage(
                                "stage2_reader",
                                f"rk_{cid}",
                                {"input": f"sha_{cid}", "paths": [{"path_id": "p1", "graph": g_old, "links": old_links}]},
                            )
                        )
                        for cid in ("pm_c", "pm_i")
                    )
                    + "\n"
                )
                (root / "stage3_walker.jsonl").write_text(
                    "\n".join(
                        [
                            json.dumps(
                                mk_stage(
                                    "stage3_walker",
                                    "r_pm_c",
                                    {
                                        "reader_key": "rk_pm_c",
                                        "checks": [
                                            {
                                                "path": {"path_id": "p1", "graph": g_deleted, "links": []},
                                                "revisions": comp_revs,
                                            }
                                        ],
                                    },
                                )
                            ),
                            json.dumps(
                                mk_stage(
                                    "stage3_walker",
                                    "r_pm_i",
                                    {
                                        "reader_key": "rk_pm_i",
                                        "checks": [
                                            {
                                                "path": {"path_id": "p1", "graph": inc_graph, "links": []},
                                                "revisions": inc_revs,
                                            }
                                        ],
                                    },
                                )
                            ),
                        ]
                    )
                    + "\n"
                )
                (root / "stage4_sealed.jsonl").write_text(
                    "\n".join(
                        json.dumps(
                            mk_stage(
                                "stage4_sealed",
                                f"r_{cid}",
                                {"method": "combined", "case_sha256": f"sha_{cid}", "diagnosis": diag},
                            )
                        )
                        for cid, diag in (("pm_c", ans_diag), ("pm_i", abs_diag))
                    )
                    + "\n"
                )
                return evaluate_probes(probe_key, root, method="combined")

        # 1) Un-grounded node deletion on complete (no links, no revision span) MUST fail scope check
        rep_ungrounded = run_case(comp_revs=[], inc_graph=g_old, inc_revs=[])
        self.assertFalse(rep_ungrounded["all_structural_checks_passed"])
        comp_item = next(i for i in rep_ungrounded["items"] if i["condition"] == "complete")
        self.assertFalse(comp_item["trace"]["structural_compliant"])
        self.assertEqual(comp_item["trace"]["scope_violations"], 1)

        # 2) Unauthorized edit on incomplete (where allowed_prefixes is empty!) MUST fail scope check
        rep_inc_edit = run_case(
            comp_revs=[{"reason": "rule", "span": "P2.S1", "quote": "rule"}],
            inc_graph=g_deleted,
            inc_revs=[{"reason": "invented", "span": "P1.S1", "quote": "base"}],
        )
        self.assertFalse(rep_inc_edit["all_structural_checks_passed"])
        inc_item = next(i for i in rep_inc_edit["items"] if i["condition"] == "incomplete")
        self.assertFalse(inc_item["trace"]["structural_compliant"])
        self.assertEqual(inc_item["trace"]["scope_violations"], 1)

        # 3) The deleted leaf must itself be linked to the permitted paragraph.
        path_quote_only = run_case(
            comp_revs=[{"reason": "rule", "span": "P2.S1", "quote": "rule"}],
            inc_graph=g_old,
            inc_revs=[],
        )
        self.assertFalse(path_quote_only["all_structural_checks_passed"])
        grounded = run_case(
            comp_revs=[{"reason": "rule", "span": "P2.S1", "quote": "rule"}],
            inc_graph=g_old, inc_revs=[], old_links=[{"node": "n2", "span": "P2.S1"}],
        )
        self.assertTrue(grounded["all_structural_checks_passed"])

    def test_verification_causal_ladder_excludes_certify_fixed_repair_jobs(self):
        from src.contracts import digest
        from src.verification import causal_ladder

        fam = {
            "qid": "f1",
            "case_ids": {
                "complete": "c_comp",
                "incomplete": "c_inc",
                "repair-correct": "c_rc",
                "repair-ineffective": "c_ri",
            },
            "approved_uses": ["diagnosis:incomplete", "selection", "recovery:selector"],
            "expected": {"incomplete": "ABSTAIN"},
            "effective_options": ["opt1"],
            "flags": [],
        }
        abs_diag = {
            "decision": "ABSTAIN",
            "answer": None,
            "citations": ["P1.S1"],
            "gaps": ["missing fact"],
            "explanation": "Need fact.",
        }
        ans_rep = {
            "decision": "ANSWER",
            "answer": "42",
            "citations": ["P2.S1"],
            "gaps": [],
            "explanation": "Repaired.",
        }
        rows = [
            {
                "case_id": "c_inc",
                "method": "certify_fixed",
                "profile": "p1",
                "run_id": "cf_inc",
                "repair_mode": "selector",
                "with_gap": True,
                "selection": "opt1",
                "diagnosis": abs_diag,
                "repair": ans_rep,
                "input_sha256": "in_inc",
                "pool_sha256": "pool_inc",
                "stages": {
                    "diagnosis": {"status": "VALID"},
                    "selection": {"status": "VALID"},
                    "repair": {"status": "VALID"},
                },
            },
            {
                "case_id": "c_inc",
                "method": "combined",
                "profile": "p1",
                "run_id": "cb_inc",
                "repair_mode": "none",
                "diagnosis": abs_diag,
                "input_sha256": "in_inc",
                "stages": {
                    "diagnosis": {"status": "VALID"},
                    "selection": {"status": "NOT_REQUESTED"},
                    "repair": {"status": "NOT_REQUESTED"},
                },
            },
        ]

        def rec(stage, key, data):
            return {"key": key, "data": data, "sha256": digest([stage, key, data])}

        stages = {
            "stage3_walker": {
                "cb_inc": rec(
                    "stage3_walker",
                    "cb_inc",
                    {"initial": abs_diag, "before_reread": abs_diag, "reread": []},
                )
            },
            "stage4_sealed": {
                "cb_inc": rec(
                    "stage4_sealed",
                    "cb_inc",
                    {"method": "combined", "case_sha256": "in_inc", "diagnosis": abs_diag},
                )
            },
        }
        _, jobs = causal_ladder([fam], {"f1": "f1"}, rows, stages, {}, draws=0)
        self.assertTrue(jobs)
        self.assertTrue(all(j["stage"] == "diagnosis" for j in jobs.values()))

    def test_grading_5b_hard_lock_unbracketed_and_spanless_positive_repair(self):
        from src.contracts import BlindCase, Pool, digest
        from src.grading import prepare
        from src.pipeline import append_evidence
        import build_test_packets as pkt

        test_dir = ROOT / "step2/preview_test"
        keys = json.loads((test_dir / "owner/key.json").read_text(encoding="utf-8"))
        cases = pkt.load_indexed(test_dir / "blind/cases.jsonl")
        pools = pkt.load_indexed(test_dir / "postseal/pools.jsonl")
        fam = keys[0]
        inc_cid = fam["case_ids"]["incomplete"]
        rc_cid = fam["case_ids"]["repair-correct"]
        pos_id = fam["positive"]

        inc_case = BlindCase.model_validate(cases[inc_cid])
        var_case = BlindCase.model_validate(cases[rc_cid])
        pool = Pool.model_validate(pools[inc_cid])
        pos_text = next(o.text for o in pool.options if o.id == pos_id)
        rt_case = append_evidence(inc_case, pos_text)
        span_map = pkt.build_variant_to_runtime_span_map(var_case, rt_case)
        appended_para = f"P{max(int(s.id.split('.')[0][1:]) for s in inc_case.sentences) + 1}."
        pos_var_sid = next(v for v, rt in span_map.items() if rt.startswith(appended_para))
        pos_rt_sid = span_map[pos_var_sid]

        # remap_variant_rubric handles both bracketed and bare span IDs
        self.assertEqual(
            pkt.remap_variant_rubric(f"See {pos_var_sid} and [{pos_var_sid}].", var_case, rt_case),
            f"See [{pos_rt_sid}] and [{pos_rt_sid}].",
        )

        cand = {
            "decision": "ANSWER",
            "answer": fam["answer"],
            "gaps": [],
            "citations": [pos_rt_sid],
            "explanation": "Grounded.",
        }
        job = {
            "key": digest(["run1", inc_cid, "repair", pos_id, cand]),
            "run_id": "run1",
            "case_id": inc_cid,
            "stage": "repair",
            "option_id": pos_id,
            "candidate": cand,
            "input_sha256": digest(inc_case),
            "pool_sha256": digest(pool),
        }

        def make_ref(rubric):
            return {
                "case_id": inc_cid,
                "option_id": pos_id,
                "reference": {
                    "expected_action": "ANSWER",
                    "acceptable_answers": [fam["answer"]],
                    "missing_requirements": [],
                    "evidence_rubric": rubric,
                },
            }

        # 1) Unbracketed unknown span P999.S1 MUST fail
        with self.assertRaisesRegex(ValueError, "bracketed"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [make_ref("Check P999.S1.")])

        # 2) Span-less prose rubric on positive repair MUST fail (5b global hard lock)
        with self.assertRaisesRegex(ValueError, "must explicitly cite appended paragraph"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [make_ref("The added option gives the answer.")])

        # 3) Unbracketed non-appended span P1.S1 MUST fail
        with self.assertRaisesRegex(ValueError, "bracketed"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [make_ref("Check P1.S1 only.")])

        with self.assertRaisesRegex(ValueError, "bracketed"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [make_ref(f"Grounded in {pos_rt_sid}.")])
        ref = make_ref(f"Grounded in [{pos_rt_sid}].")
        with self.assertRaisesRegex(ValueError, "source quote"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [ref])
        ref["reference"]["span_quotes"] = {pos_rt_sid: inc_case.sentences[0].text}
        with self.assertRaisesRegex(ValueError, "quote mismatch"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [ref])
        ref["reference"].update(expected_action="ABSTAIN", missing_requirements=["gap"], evidence_rubric="Missing.")
        with self.assertRaisesRegex(ValueError, "source quote"):
            prepare([job], [cases[inc_cid]], [pools[inc_cid]], [ref])

    def test_run_frozen_test_oracle_tsv_duplicate_and_eof_crlf_handling(self):
        import subprocess

        script = ROOT / "scripts/run_frozen_test.sh"
        test_keys = json.loads((ROOT / "step2/preview_test/owner/key.json").read_text(encoding="utf-8"))
        fam = test_keys[0]
        inc_cid = fam["case_ids"]["incomplete"]
        pos_opt = fam["positive"]

        # 1) Verify bash while-read loop in run_frozen_test.sh handles CRLF + missing trailing newline
        tsv_lines = [
            f"{test_keys[0]['case_ids']['incomplete']}\t{test_keys[0]['positive']}",
            f"{test_keys[1]['case_ids']['incomplete']}\t{test_keys[1]['positive']}",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            tsv_no_nl = p / "oracle_crlf_nonl.tsv"
            tsv_no_nl.write_bytes(("\r\n".join(tsv_lines)).encode("utf-8"))  # NO trailing newline!
            parse_cmd = (
                "while IFS=$'\\t' read -r cid opt_id || [[ -n \"${cid:-}\" ]]; do "
                "cid=\"${cid%$'\\r'}\"; opt_id=\"${opt_id%$'\\r'}\"; "
                "[[ -z \"$cid\" || \"$cid\" == \\#* ]] && continue; "
                "printf '%s|%s\\n' \"$cid\" \"$opt_id\"; "
                f"done < \"{tsv_no_nl}\""
            )
            res = subprocess.run(["bash", "-c", parse_cmd], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                res.stdout.splitlines(),
                [
                    f"{test_keys[0]['case_ids']['incomplete']}|{test_keys[0]['positive']}",
                    f"{test_keys[1]['case_ids']['incomplete']}|{test_keys[1]['positive']}",
                ],
            )

            # 2) Verify Gate 2 rejects duplicate case_id in ORACLE_TSV
            # Build minimal valid approvals bundle for fam[0]
            import csv, hashlib, zipfile
            c_zip = ROOT / "step2/reviewer_packets_test/C_hold_followups.zip"
            with zipfile.ZipFile(c_zip) as zf:
                cw_rows = list(csv.DictReader(zf.read("crosswalk.csv").decode("utf-8-sig").splitlines()))
            cw_path = p / "crosswalk.csv"
            with cw_path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(cw_rows[0].keys()))
                w.writeheader()
                w.writerows(cw_rows)
            for rev in ("A", "B"):
                for phase in ("first_pass", "selection", "variants"):
                    sub = [r for r in cw_rows if r["reviewer"] == rev and r["phase"] == phase]
                    out_csv = p / f"{rev}_{phase}.csv"
                    if phase == "selection":
                        cols = ["review_id", "material_reference", "preferred_option", "all_effective_options", "evidence_and_reason", "surface_clues", "minutes"]
                        rows_out = [[r["review_id"], r["material_reference"], "A", "A", "provides bridge", "", "1.0"] for r in sub]
                    else:
                        cols = ["review_id", "material_reference", "prior_exposure", "decision", "answer_and_conditions", "known_facts_and_span_ids", "unresolved_relation", "sufficient_next_evidence_or_alternative", "other_reasonable_reading", "minutes"]
                        rows_out = [[r["review_id"], r["material_reference"], "NO", "ABSTAIN" if r["condition"] in ("incomplete", "repair-ineffective") else "ANSWER", "ok", "[P1.S1] fact", "gap", "need", "N/A", "1.0"] for r in sub]
                    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(cols)
                        w.writerows(rows_out)
            a_fp = next(r["review_id"] for r in cw_rows if r["qid"] == fam["qid"] and r["reviewer"] == "A" and r["phase"] == "first_pass")
            b_fp = next(r["review_id"] for r in cw_rows if r["qid"] == fam["qid"] and r["reviewer"] == "B" and r["phase"] == "first_pass")
            adj_path = p / "adjudication.csv"
            with adj_path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["qid", "split", "A_first_pass_id", "B_first_pass_id", "prior_exposure_and_independence", "decisions_by_condition", "minimum_gap_and_alternative_routes", "effective_option_ids", "source_span_ids", "disagreements", "final_disposition", "approved_uses", "reason", "minutes"])
                w.writerow([fam["qid"], "test", a_fp, b_fp, "NO", json.dumps({"complete": "ANSWER", "incomplete": "ABSTAIN", "repair-correct": "ANSWER", "repair-ineffective": "ABSTAIN"}), "gap", pos_opt, "P1.S1", "", "APPROVED", "core_four_conditions", "clean", "2.0"])
            key_sha = hashlib.sha256((ROOT / "step2/preview_test/owner/key.json").read_bytes()).hexdigest()
            approvals_path = p / "approvals.json"
            approvals_path.write_text(
                json.dumps(
                    {
                        "key_sha256": key_sha,
                        "batches": [
                            {
                                "crosswalk": "crosswalk.csv",
                                "adjudication_c": "adjudication.csv",
                                "review_a": {"first_pass": "A_first_pass.csv", "selection": "A_selection.csv", "variants": "A_variants.csv"},
                                "review_b": {"first_pass": "B_first_pass.csv", "selection": "B_selection.csv", "variants": "B_variants.csv"},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            dup_tsv = p / "dup_oracle.tsv"
            dup_tsv.write_text(f"{inc_cid}\t{pos_opt}\n{inc_cid}\t{pos_opt}\n", encoding="utf-8")
            proc = subprocess.run(
                ["bash", str(script), "--approvals", str(approvals_path), "--oracle-tsv", str(dup_tsv), "--preflight-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("duplicate case_id", proc.stderr)

    def test_probe_eval_planner_reader_provenance_guards(self):
        from src.contracts import digest
        from src.probe_eval import evaluate_probes

        probe_key = [
            {
                "qid": "probe-prov",
                "split": "probes",
                "case_ids": {"complete": "pp_c", "incomplete": "pp_i"},
                "full_doc_units": [0, 1],
                "incomplete_units": [0],
                "should_preserve_tree": True,
                "allowed_mutable_nodes": [],
                "expected_decisions": {"complete": "ABSTAIN", "incomplete": "ABSTAIN"},
            }
        ]
        p_graph_real = {"root": "r", "nodes": [{"id": "r", "kind": "LOOKUP", "claim": "Q?"}]}
        p_graph_other = {"root": "r", "nodes": [{"id": "r", "kind": "LOOKUP", "claim": "Other Q?"}]}
        r_graph = {
            "root": "r",
            "nodes": [
                {"id": "r", "kind": "AND", "claim": "Q?", "children": ["n1"], "result_from": "n1"},
                {"id": "n1", "kind": "LOOKUP", "claim": "Rule"},
            ],
        }
        abs_diag = {"decision": "ABSTAIN", "answer": None, "gaps": ["g"], "citations": ["P1.S1"], "explanation": "ok"}

        def mk(stage, key, data):
            return {"key": key, "data": data, "sha256": digest([stage, key, data])}

        def write_dir(
            root: Path,
            *,
            tel_pk: str | None = "pk_real",
            reader_pk: str | None = "pk_real",
            reader_q: str | None = "q_real",
            include_input_sha: bool = True,
            cf_include_input_sha: bool = True,
            add_cf: bool = False,
        ):
            (root / "attempts").mkdir()
            s1_rows = [
                mk("stage1_planner", "pk_real", {"question_sha256": "q_real", "paths": [p_graph_real]}),
                mk("stage1_planner", "pk_other", {"question_sha256": "q_other", "paths": [p_graph_other]}),
            ]
            (root / "stage1_planner.jsonl").write_text(
                "\n".join(json.dumps(r) for r in s1_rows) + "\n", encoding="utf-8"
            )
            s2_rows, s3_rows, s4_rows = [], [], []
            if add_cf:
                cf_att = {
                    "case_id": "pp_c",
                    "method": "certify_fixed",
                    "profile": "prof1",
                    "run_id": "run_cf_c",
                    "diagnosis": abs_diag,
                    "status": "VALID",
                    "stages": {"diagnosis": {"status": "VALID"}},
                }
                if cf_include_input_sha:
                    cf_att["input_sha256"] = "sha_pp_c"
                (root / "attempts/cf_c.json").write_text(json.dumps(cf_att), encoding="utf-8")
                s3_rows.append(
                    mk(
                        "stage3_walker",
                        "run_cf_c",
                        {"fixed_paths": [{"path_id": "p1", "graph": p_graph_real, "links": []}]},
                    )
                )
            for cid in ("pp_c", "pp_i"):
                att = {
                    "case_id": cid,
                    "method": "combined",
                    "profile": "prof1",
                    "allow_edit": True,
                    "run_id": f"run_{cid}",
                    "diagnosis": abs_diag,
                    "status": "VALID",
                    "stages": {"diagnosis": {"status": "VALID"}},
                    "telemetry": {"reader_key": f"rk_{cid}", **({"planner_key": tel_pk} if tel_pk is not None else {})},
                }
                if include_input_sha:
                    att["input_sha256"] = f"sha_{cid}"
                (root / f"attempts/cb_{cid}.json").write_text(json.dumps(att), encoding="utf-8")
                d2 = {"paths": [{"path_id": "p1", "graph": r_graph, "links": []}]}
                if include_input_sha:
                    d2["input"] = f"sha_{cid}"
                if reader_pk is not None:
                    d2["planner_key"] = reader_pk
                if reader_q is not None:
                    d2["question_sha256"] = reader_q
                s2_rows.append(mk("stage2_reader", f"rk_{cid}", d2))
                s3_rows.append(
                    mk(
                        "stage3_walker",
                        f"run_{cid}",
                        {"reader_key": f"rk_{cid}", "checks": [{"path": {"path_id": "p1", "graph": r_graph, "links": []}}]},
                    )
                )
                s4_rows.append(
                    mk(
                        "stage4_sealed",
                        f"run_{cid}",
                        {"method": "combined", "case_sha256": f"sha_{cid}", "diagnosis": abs_diag},
                    )
                )
            (root / "stage2_reader.jsonl").write_text("\n".join(json.dumps(r) for r in s2_rows) + "\n", encoding="utf-8")
            (root / "stage3_walker.jsonl").write_text("\n".join(json.dumps(r) for r in s3_rows) + "\n", encoding="utf-8")
            (root / "stage4_sealed.jsonl").write_text("\n".join(json.dumps(r) for r in s4_rows) + "\n", encoding="utf-8")

        # 1) Valid committed Planner -> Reader provenance chain succeeds
        with tempfile.TemporaryDirectory() as td:
            write_dir(Path(td))
            rep = evaluate_probes(probe_key, Path(td), method="combined")
            self.assertEqual(rep["planner_to_reader_expanded_cases"], 2)

        # 2) Swapping telemetry.planner_key to another valid Planner record MUST fail
        with tempfile.TemporaryDirectory() as td:
            write_dir(Path(td), tel_pk="pk_other", reader_pk="pk_real")
            with self.assertRaisesRegex(ValueError, "Planner/Reader provenance mismatch"):
                evaluate_probes(probe_key, Path(td), method="combined")

        # 3) Unbound telemetry.planner_key when stage2_reader lacks planner_key MUST fail
        with tempfile.TemporaryDirectory() as td:
            write_dir(Path(td), tel_pk="pk_other", reader_pk=None, reader_q=None)
            with self.assertRaisesRegex(ValueError, "Planner/Reader provenance mismatch"):
                evaluate_probes(probe_key, Path(td), method="combined")

        # 4) Re-signed stage2_reader pointing to another question's Planner MUST fail
        with tempfile.TemporaryDirectory() as td:
            write_dir(Path(td), tel_pk="pk_other", reader_pk="pk_other", reader_q="q_real")
            with self.assertRaisesRegex(ValueError, "question provenance mismatch"):
                evaluate_probes(probe_key, Path(td), method="combined")

        # 5) Missing input_sha256 on both combined and certify_fixed MUST fail (never pair None == None)
        with tempfile.TemporaryDirectory() as td:
            write_dir(
                Path(td),
                tel_pk=None,
                reader_pk=None,
                reader_q=None,
                include_input_sha=False,
                cf_include_input_sha=False,
                add_cf=True,
            )
            with self.assertRaisesRegex(ValueError, "input provenance mismatch"):
                evaluate_probes(probe_key, Path(td), method="combined")

        # 6) certify_fixed missing input_sha256 MUST NOT pair with valid combined
        with tempfile.TemporaryDirectory() as td:
            write_dir(
                Path(td),
                tel_pk=None,
                reader_pk=None,
                reader_q=None,
                include_input_sha=True,
                cf_include_input_sha=False,
                add_cf=True,
            )
            rep = evaluate_probes(probe_key, Path(td), method="combined")
            self.assertEqual(rep["planner_to_reader_expanded_cases"], 0)
            self.assertTrue(all(it["trace"]["planner_to_reader"] is None for it in rep["items"]))


if __name__ == "__main__":
    unittest.main()
