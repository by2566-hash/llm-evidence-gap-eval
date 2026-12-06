"""Regression tests for Track 3 Dev calibration assembly and 12/08–12/09 post-review helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "step2") not in sys.path:
    sys.path.insert(0, str(ROOT / "step2"))

import assemble_track3_cal as t3  # noqa: E402
import build_test_packets as pkt  # noqa: E402
import post_review_helper as prh  # noqa: E402
from src.calibration import agreement, check_gates  # noqa: E402
from src.contracts import BlindCase, Pool, canonical, digest  # noqa: E402
from src.evaluation import load_ratings, read_jsonl  # noqa: E402
from src.grading import prepare  # noqa: E402
from src.pipeline import append_evidence  # noqa: E402


class Phase3AToolingTests(unittest.TestCase):
    def test_track3_dev_cal_bundle_strictly_blind_unique_and_5b_valid(self):
        cal_dir = ROOT / "private/track3_dev_cal"
        jobs = read_jsonl(cal_dir / "cal_jobs.jsonl")
        refs = read_jsonl(cal_dir / "cal_references.jsonl")
        cases = read_jsonl(ROOT / "step2/preview/blind/cases.jsonl")
        pools = read_jsonl(ROOT / "step2/preview/postseal/pools.jsonl")
        cw = json.loads((cal_dir / "owner_crosswalk.json").read_text(encoding="utf-8"))

        self.assertEqual(len(jobs), 30)
        self.assertEqual(len(cw["items"]), 30)
        self.assertEqual(cw["LICENSE_STATUS"], "UNKNOWN")

        # Every candidate is strictly unique
        dedup = {
            (j["case_id"], j["stage"], j["option_id"], canonical(j["candidate"]))
            for j in jobs
        }
        self.assertEqual(len(dedup), 30)

        # Passes src.grading.prepare() including 5b global hard lock
        materials = prepare(jobs, cases, pools, refs)
        self.assertEqual(len(materials), 30)

        # Strict blindness in human_blind_review.md (no method/model/run leaks)
        md = (cal_dir / "human_blind_review.md").read_text(encoding="utf-8")
        for forbidden in (
            "certify_fixed",
            "identify_verify",
            "deepseek",
            "flash_pilot",
            "step2_9_verify",
            "dev_full",
            "v4_pro_pilot",
            "revoke-only",
            "allow_edit",
        ):
            self.assertNotIn(forbidden, md.lower(), f"Blind leak found in booklet: {forbidden}")

        # Strict zero AI pre-filled grades in human_blind_ratings.csv
        with (cal_dir / "human_blind_ratings.csv").open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 30)
        self.assertEqual([r["alias"] for r in rows], [f"CAL-{i:02d}" for i in range(1, 31)])
        for r in rows:
            for col in (
                "decision_correct",
                "answer_correct",
                "answer_supported",
                "gap_coverage",
                "extra_gap_requests",
                "justification",
            ):
                self.assertEqual(r[col], "", f"Pre-filled value found in {r['alias']}.{col}")

        # Test convert_human_csv round-trip with synthetic multi-class human ratings -> passes all calibration gates
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            filled_csv = p / "filled.csv"
            abs_counter = 0
            ans_counter = 0
            with filled_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "alias",
                        "decision_correct",
                        "answer_correct",
                        "answer_supported",
                        "gap_coverage",
                        "extra_gap_requests",
                        "justification",
                    ]
                )
                for item in cw["items"]:
                    alias = item["alias"]
                    _, cand, ref = materials[item["key"]]
                    dec_ok = cand.decision == ref.expected_action
                    if cand.decision == "ANSWER":
                        if ref.acceptable_answers:
                            ans_ok = (ans_counter % 2 == 0)
                            ans_sup = dec_ok and ans_ok
                            ans_counter += 1
                            ans_ok_cell = str(ans_ok).lower()
                        else:
                            ans_ok_cell = ""
                            ans_sup = False
                        w.writerow([alias, str(dec_ok).lower(), ans_ok_cell, str(ans_sup).lower(), "not_applicable", "", "checked"])
                    elif ref.expected_action == "ABSTAIN":
                        cov = ("complete", "partial", "none")[abs_counter % 3]
                        extra = (abs_counter % 2 == 1)
                        abs_counter += 1
                        w.writerow([alias, "true", "", "", cov, str(extra).lower(), "checked gap"])
                    else:
                        w.writerow([alias, "false", "", "", "not_applicable", "", "unnecessary abstain"])

            out_jsonl = p / "cal_human.jsonl"
            res = t3.convert_human_csv(cal_dir, filled_csv, out_jsonl)
            self.assertEqual(res["converted"], 30)
            human_map = load_ratings(read_jsonl(out_jsonl))
            cal_res = agreement(jobs, human_map, human_map)
            self.assertEqual(
                check_gates(
                    cal_res,
                    min_kappa=0.75,
                    require_zero_applicability_disagreements=True,
                    max_abs_bias=0.15,
                ),
                [],
            )

    def test_post_review_helper_export_oracle_remap_and_summarize(self):
        test_dir = ROOT / "step2/preview_test"
        key_path = test_dir / "owner/key.json"
        cases_path = test_dir / "blind/cases.jsonl"
        pools_path = test_dir / "postseal/pools.jsonl"
        keys = json.loads(key_path.read_text(encoding="utf-8"))
        cases = pkt.load_indexed(cases_path)
        pools = pkt.load_indexed(pools_path)
        fam = keys[0]
        inc_cid = fam["case_ids"]["incomplete"]
        rc_cid = fam["case_ids"]["repair-correct"]
        pos_id = fam["positive"]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # 1) Build minimal valid approvals.json for fam[0]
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
                        rows_out = [[r["review_id"], r["material_reference"], "A", "A", "bridge", "", "1.0"] for r in sub]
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
                w.writerow([fam["qid"], "test", a_fp, b_fp, "NO", json.dumps({"complete": "ANSWER", "incomplete": "ABSTAIN", "repair-correct": "ANSWER", "repair-ineffective": "ABSTAIN"}), "gap", pos_id, "P1.S1", "", "APPROVED", "core_four_conditions", "clean", "2.0"])
            approvals_path = p / "approvals.json"
            approvals_path.write_text(
                json.dumps(
                    {
                        "key_sha256": hashlib.sha256(key_path.read_bytes()).hexdigest(),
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

            # 2) export_oracle_tsv -> verified by run_frozen_test.sh --preflight-only
            oracle_tsv = p / "oracle.tsv"
            exp_res = prh.export_oracle_tsv(key_path, approvals_path, oracle_tsv)
            self.assertEqual(exp_res["exported_rows"], 1)
            proc = subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/run_frozen_test.sh"),
                    "--approvals",
                    str(approvals_path),
                    "--oracle-tsv",
                    str(oracle_tsv),
                    "--preflight-only",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # 3) remap_rubrics_file -> passes src.grading.prepare() 5b global hard lock
            inc_case = BlindCase.model_validate(cases[inc_cid])
            var_case = BlindCase.model_validate(cases[rc_cid])
            pool = Pool.model_validate(pools[inc_cid])
            pos_txt = next(o.text for o in pool.options if o.id == pos_id)
            rt_case = append_evidence(inc_case, pos_txt)
            span_map = pkt.build_variant_to_runtime_span_map(var_case, rt_case)
            appended_para = f"P{max(int(s.id.split('.')[0][1:]) for s in inc_case.sentences) + 1}."
            pos_var_sid = next(v for v, rt in span_map.items() if rt.startswith(appended_para))
            pos_rt_sid = span_map[pos_var_sid]

            draft_refs = p / "draft_refs.jsonl"
            clean_refs = p / "clean_refs.jsonl"
            draft_refs.write_text(
                canonical(
                    {
                        "case_id": inc_cid,
                        "option_id": pos_id,
                        "source_variant_condition": "repair-correct",
                        "reference": {
                            "expected_action": "ANSWER",
                            "acceptable_answers": [fam["answer"]],
                            "missing_requirements": [],
                            "evidence_rubric": f"Must cite [{pos_var_sid}].",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rem_res = prh.remap_rubrics_file(key_path, cases_path, pools_path, draft_refs, clean_refs)
            self.assertEqual(rem_res["remapped"], 1)

            cand = {"decision": "ANSWER", "answer": fam["answer"], "gaps": [], "citations": [pos_rt_sid], "explanation": "ok"}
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
            prepared = prepare([job], [cases[inc_cid]], [pools[inc_cid]], read_jsonl(clean_refs))
            self.assertIn(job["key"], prepared)

            # 4) summarize_results smoke test on empty/minimal arm dir produces all Markdown sections
            main_arm = p / "main_arm"
            (main_arm / "attempts").mkdir(parents=True)
            ratings_file = p / "ratings.jsonl"
            ratings_file.write_text("", encoding="utf-8")
            payload, md = prh.summarize_results(
                key_path=key_path,
                approvals_path=approvals_path,
                ratings_path=ratings_file,
                main_arm=main_arm,
                bootstrap=0,
            )
            self.assertEqual(payload["approved_families"], 1)
            self.assertEqual(payload["LICENSE_STATUS"], "UNKNOWN")
            self.assertIn("## Table 1:", md)
            self.assertIn("## Table 1b:", md)
            self.assertIn("## Table 3:", md)


if __name__ == "__main__":
    unittest.main()
