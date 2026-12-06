import csv
import hashlib
import json
import unittest
from pathlib import Path

from src.calibration import agreement
from src.evaluation import (
    approved_families,
    human_decisions,
    load_ratings,
    read_jsonl,
    report,
    run_records,
)
from src.grading import prepare
from src.verification import verification


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "private"
PREVIEW = ROOT / "step2" / "preview"
FIXTURE = ROOT / "runs" / "stage2_dryrun_fixture"


class Priority3DryRunTests(unittest.TestCase):
    def test_receipt_sha256_and_crosswalk_identity(self):
        with (PRIVATE / "receipt.csv").open(encoding="utf-8-sig") as handle:
            receipt_rows = {
                (r["reviewer"], r["phase"]): r for r in csv.DictReader(handle)
            }
        self.assertEqual(len(receipt_rows), 6)
        for rev, fname in (("A", "A_first_pass.csv"), ("B", "B_first_pass.csv")):
            digest_hex = hashlib.sha256((PRIVATE / fname).read_bytes()).hexdigest()
            self.assertEqual(receipt_rows[rev, "first_pass"]["returned_file_sha256"], digest_hex)
            self.assertEqual(receipt_rows[rev, "selection"]["returned_file_sha256"], "")
            self.assertEqual(receipt_rows[rev, "variants"]["returned_file_sha256"], "")

        with (PRIVATE / "crosswalk.csv").open(encoding="utf-8-sig") as handle:
            cw = {
                (r["reviewer"], r["phase"], r["review_id"], r["material_reference"]): r["qid"]
                for r in csv.DictReader(handle)
            }
        with (PRIVATE / "A_first_pass.csv").open(encoding="utf-8-sig") as handle:
            a_rows = list(csv.DictReader(handle))
        with (PRIVATE / "B_first_pass.csv").open(encoding="utf-8-sig") as handle:
            b_rows = list(csv.DictReader(handle))
        self.assertEqual(len(a_rows), 3)
        self.assertEqual(len(b_rows), 3)
        for rev, rows in (("A", a_rows), ("B", b_rows)):
            for r in rows:
                self.assertIn((rev, "first_pass", r["review_id"], r["material_reference"]), cw)

    def test_calibration_brief_is_non_spoiler(self):
        brief = (PRIVATE / "A_B_calibration_brief.md").read_text(encoding="utf-8")
        for required in ("dev-15", "4hop3", "0.1 min", "prior_exposure", "other_reasonable_reading", "selection.zip"):
            self.assertIn(required, brief)
        for forbidden in (
            "options.md",
            "C_hold_followups",
            "A_selection",
            "B_selection",
            "12 June 1929",
            "more than 3 months",
            "May 1990",
        ):
            self.assertNotIn(forbidden, brief)

    def test_dryrun_evaluation_verification_grading_and_calibration(self):
        key_bytes = (PREVIEW / "owner" / "key.json").read_bytes()
        key_sha = hashlib.sha256(key_bytes).hexdigest()
        key = json.loads(key_bytes)
        approvals_path = PRIVATE / "approvals.json"
        self.assertEqual(json.loads(approvals_path.read_text())["key_sha256"], key_sha)

        decisions = human_decisions(approvals_path, key, key_sha)
        self.assertEqual(decisions["dev-15"][0], {"calibration_only"})
        self.assertEqual(decisions["4hop3__373866_5189_276146_86687"][0], {"calibration_only"})
        selected, groups = approved_families(key, decisions, "development")
        self.assertEqual([f["qid"] for f in selected], ["02b62fce087211ebbd64ac1f6bf848b6"])

        arms = {
            "direct": ("direct", run_records(FIXTURE / "direct")),
            "combined_revoke_only": ("combined", run_records(FIXTURE / "combined_revoke_only")),
        }
        ratings = load_ratings(read_jsonl(PRIVATE / "dryrun_judge.jsonl"))
        tables, jobs = report(selected, groups, arms, ratings, ("direct", "combined_revoke_only"), draws=10, seed=1011)
        self.assertGreater(len(jobs), 0)
        comb = tables["all_adjudicated"]["arms"]["combined_revoke_only"]["metrics"]
        self.assertEqual(comb["gap_id_strict_incomplete"]["rate"], 1.0)
        direct = tables["all_adjudicated"]["arms"]["direct"]["metrics"]
        self.assertEqual(direct["gap_id_strict_incomplete"]["rate"], 0.0)

        stages = {}
        comb_dir = FIXTURE / "combined_revoke_only"
        for name in ("stage2_reader", "stage3_walker", "stage4_sealed"):
            records = read_jsonl(comb_dir / f"{name}.jsonl")
            stages[name] = {r["key"]: r for r in records}
        vtable, vjobs = verification(selected, run_records(comb_dir), stages, "combined", {})
        self.assertGreater(len(vjobs), 0)
        self.assertEqual(vtable["planned_run_statuses"], {"VALID": 1})

        materials = prepare(
            read_jsonl(PRIVATE / "jobs.jsonl"),
            read_jsonl(PREVIEW / "blind" / "cases.jsonl"),
            read_jsonl(PREVIEW / "postseal" / "pools.jsonl"),
            read_jsonl(PRIVATE / "references.jsonl"),
        )
        self.assertEqual(len(materials), len(jobs))

        cal = agreement(
            read_jsonl(PRIVATE / "jobs.jsonl"),
            load_ratings(read_jsonl(PRIVATE / "dryrun_human.jsonl")),
            ratings,
        )
        self.assertEqual(cal["sampled_outputs"], len(jobs))
        self.assertEqual(cal["paired_outputs"], len(jobs))
        self.assertEqual(cal["fields"]["decision_correct"]["cohens_kappa"], 1.0)
