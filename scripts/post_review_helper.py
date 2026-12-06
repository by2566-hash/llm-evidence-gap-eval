"""Post-review 12/08–12/09 automation helper: Oracle TSV export, variant rubric remapping, and Table 1–4 summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "step2") not in sys.path:
    sys.path.insert(0, str(ROOT / "step2"))

import build_test_packets as pkt  # noqa: E402
from src.contracts import BlindCase, Pool, canonical  # noqa: E402
from src.evaluation import (  # noqa: E402
    approved_families,
    human_decisions,
    load_ratings,
    read_jsonl,
    report,
    run_records,
)
from src.judge import Reference  # noqa: E402
from src.pipeline import METHODS, append_evidence  # noqa: E402
from src.probe_eval import evaluate_probes  # noqa: E402
from src.verification import causal_ladder, verification  # noqa: E402


def export_oracle_tsv(key_path: Path, approvals_path: Path, out_tsv: Path, *, split: str = "test") -> dict:
    raw = key_path.read_bytes()
    families = json.loads(raw.decode("utf-8"))
    decisions = human_decisions(approvals_path, families, hashlib.sha256(raw).hexdigest())
    selected, _ = approved_families(families, decisions, split=split)
    lines = []
    for fam in selected:
        if "recovery:oracle" not in fam["approved_uses"]:
            continue
        if not fam["effective_options"]:
            raise ValueError(f"Approved oracle family {fam['qid']} lacks effective_options")
        lines.append(f"{fam['case_ids']['incomplete']}\t{fam['effective_options'][0]}")
    if not lines:
        raise ValueError("No C-approved recovery:oracle families found")
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"exported_rows": len(lines), "out": str(out_tsv)}


def remap_rubrics_file(
    key_path: Path, cases_path: Path, pools_path: Path, in_refs: Path, out_refs: Path
) -> dict:
    """Remap any draft repair reference marked with source_variant_condition into runtime append_evidence spans."""
    keys = json.loads(key_path.read_text(encoding="utf-8"))
    by_inc = {f["case_ids"]["incomplete"]: f for f in keys}
    cases = {
        c["case_id"]: BlindCase.model_validate(c)
        for c in read_jsonl(cases_path)
    }
    pools = {
        p["case_id"]: Pool.model_validate(p)
        for p in read_jsonl(pools_path)
    }
    rows = read_jsonl(in_refs)
    remapped_count = 0
    out_rows = []
    for row in rows:
        item = dict(row)
        var_cond = item.pop("source_variant_condition", None)
        ref = dict(item["reference"])
        if var_cond is not None:
            inc_cid = item["case_id"]
            opt_id = item["option_id"]
            if inc_cid not in by_inc or opt_id is None:
                raise ValueError(f"source_variant_condition requires an incomplete case_id and non-null option_id: {item}")
            fam = by_inc[inc_cid]
            variant_options = {"repair-correct": fam["positive"], "repair-ineffective": fam["ineffective"]}
            if variant_options.get(var_cond) != opt_id:
                raise ValueError("variant condition does not match the adjudicated option")
            var_cid = fam["case_ids"][var_cond]
            pool = pools[inc_cid]
            chosen = next((o for o in pool.options if o.id == opt_id), None)
            if chosen is None:
                raise ValueError(f"option {opt_id!r} not in pool for {inc_cid}")
            rt_case = append_evidence(cases[inc_cid], chosen.text)
            ref["span_quotes"] = {}
            ref["evidence_rubric"] = pkt.remap_variant_rubric(
                ref["evidence_rubric"], cases[var_cid], rt_case, span_quotes=ref["span_quotes"]
            )
            remapped_count += 1
        Reference.model_validate(ref)
        item["reference"] = ref
        out_rows.append(item)

    out_refs.parent.mkdir(parents=True, exist_ok=True)
    out_refs.write_text("".join(canonical(r) + "\n" for r in out_rows), encoding="utf-8")
    return {"total_references": len(out_rows), "remapped": remapped_count, "out": str(out_refs)}


def _load_stages(run_dir: Path) -> dict[str, dict]:
    stages = {}
    for name in ("stage2_reader", "stage3_walker", "stage4_sealed"):
        p = run_dir / f"{name}.jsonl"
        if p.is_file():
            recs = read_jsonl(p)
            stages[name] = {r["key"]: r for r in recs}
    return stages


def _fmt_rate(metric_dict: dict | None) -> str:
    if not metric_dict:
        return "—"
    rate = metric_dict.get("rate")
    num = metric_dict.get("numerator_confirmed", 0)
    den = metric_dict.get("denominator", 0)
    if rate is None:
        return f"pending ({num}/{den})"
    return f"{rate:.3f} ({num}/{den})"


def summarize_results(
    *,
    key_path: Path,
    approvals_path: Path,
    ratings_path: Path,
    main_arm: Path,
    no_gap_arm: Path | None = None,
    oracle_arm: Path | None = None,
    probes_key: Path | None = None,
    probes_revoke_arm: Path | None = None,
    probes_edit_arm: Path | None = None,
    split: str = "test",
    bootstrap: int = 1000,
    seed: int = 1011,
) -> tuple[dict, str]:
    raw_key = key_path.read_bytes()
    key_sha = hashlib.sha256(raw_key).hexdigest()
    families_all = json.loads(raw_key.decode("utf-8"))
    decisions = human_decisions(approvals_path, families_all, key_sha)
    selected, groups = approved_families(families_all, decisions, split=split)
    ratings = load_ratings(read_jsonl(ratings_path))

    main_rows = run_records(main_arm)
    arms = {m: (m, main_rows) for m in METHODS}
    main_tables, _ = report(
        selected,
        groups,
        arms,
        ratings,
        pair=("certify_fixed", "combined"),
        draws=bootstrap,
        seed=seed,
    )

    selector_ablation = None
    if no_gap_arm is not None and no_gap_arm.exists():
        sel_arms = {
            "combined_with_gap": ("combined", main_rows),
            "combined_without_gap": ("combined", run_records(no_gap_arm)),
        }
        selector_ablation, _ = report(
            selected,
            groups,
            sel_arms,
            ratings,
            pair=("combined_without_gap", "combined_with_gap"),
            draws=bootstrap,
            seed=seed,
        )

    oracle_tables = None
    if oracle_arm is not None and oracle_arm.exists():
        orc_rows = run_records(oracle_arm)
        orc_arms = {m: (m, orc_rows) for m in METHODS}
        oracle_tables, _ = report(
            selected,
            groups,
            orc_arms,
            ratings,
            pair=("certify_fixed", "combined"),
            draws=bootstrap,
            seed=seed,
        )

    stages = _load_stages(main_arm)
    verif_table, _ = verification(selected, main_rows, stages, "combined", ratings)
    ladder_table, _ = causal_ladder(
        selected, groups, main_rows, stages, ratings, draws=bootstrap, seed=seed
    )

    probe_reports = {}
    if probes_key is not None and probes_key.exists():
        p_keys = json.loads(probes_key.read_text(encoding="utf-8"))
        if probes_revoke_arm is not None and probes_revoke_arm.exists():
            probe_reports["revoke_only"] = evaluate_probes(
                p_keys, probes_revoke_arm, method="combined", planner_runs_dir=probes_revoke_arm
            )
        if probes_edit_arm is not None and probes_edit_arm.exists():
            probe_reports["allow_edit"] = evaluate_probes(
                p_keys,
                probes_edit_arm,
                method="combined",
                planner_runs_dir=probes_revoke_arm,
            )

    payload = {
        "key_sha256": key_sha,
        "approved_families": len(selected),
        "LICENSE_STATUS": "UNKNOWN",
        "table1_main": main_tables["all_adjudicated"],
        "table1b_causal_ladder": ladder_table,
        "table2_selector_ablation": (
            selector_ablation["all_adjudicated"] if selector_ablation else None
        ),
        "table2_oracle": oracle_tables["all_adjudicated"] if oracle_tables else None,
        "table3_verification": verif_table,
        "table4_probes": probe_reports,
    }

    md = [
        "# Frozen Test & Full-Doc Probes Summary Tables (`LICENSE_STATUS=UNKNOWN`)",
        "",
        f"- **Frozen Key SHA-256**: `{key_sha}` | **Approved Families**: `{len(selected)}`",
        "",
        "## Table 1: Five-Method Main Comparison (`all_adjudicated`)",
        "",
        "| Method | `gap_id_strict_incomplete` | `gap_id_strict` (24) | `unsupported_all` (48) | `unnec_abstain_complete` | `selection_acc` | `recovery_selector` | `recovery_oracle` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    t1_arms = main_tables["all_adjudicated"]["arms"]
    orc_arms_tbl = oracle_tables["all_adjudicated"]["arms"] if oracle_tables else {}
    for m in METHODS:
        mm = t1_arms[m]["metrics"]
        om = orc_arms_tbl.get(m, {}).get("metrics", {})
        md.append(
            f"| `{m}` | {_fmt_rate(mm.get('gap_id_strict_incomplete'))} | {_fmt_rate(mm.get('gap_id_strict'))} | "
            f"{_fmt_rate(mm.get('unsupported_all'))} | {_fmt_rate(mm.get('unnecessary_abstention_complete'))} | "
            f"{_fmt_rate(mm.get('selection_accuracy'))} | {_fmt_rate(mm.get('supported_recovery_selector'))} | "
            f"{_fmt_rate(om.get('supported_recovery_oracle'))} |"
        )

    md.extend(
        [
            "",
            "## Table 1b: Four-Rung Pre-Seal Causal Ladder (`$0` Extra Inference)",
            "",
            "| Rung | `gap_id_strict_incomplete` | `gap_id_strict` | `unsupported_all` | `unnec_abstain_complete` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for rung in ("certify_fixed", "reader_only", "reader_walker", "combined"):
        rm = ladder_table["rungs"][rung]["metrics"]
        md.append(
            f"| `{rung}` | {_fmt_rate(rm.get('gap_id_strict_incomplete'))} | {_fmt_rate(rm.get('gap_id_strict'))} | "
            f"{_fmt_rate(rm.get('unsupported_all'))} | {_fmt_rate(rm.get('unnecessary_abstention_complete'))} |"
        )

    if selector_ablation:
        sa = selector_ablation["all_adjudicated"]
        md.extend(
            [
                "",
                "## Table 2: Paired Selector Ablation (`with_gap` vs `without_gap`)",
                "",
                "| Arm | `selection_accuracy` | `supported_recovery_selector` |",
                "| :--- | :---: | :---: |",
            ]
        )
        for lbl in ("combined_with_gap", "combined_without_gap"):
            sm = sa["arms"][lbl]["metrics"]
            md.append(
                f"| `{lbl}` | {_fmt_rate(sm.get('selection_accuracy'))} | {_fmt_rate(sm.get('supported_recovery_selector'))} |"
            )

    md.extend(
        [
            "",
            "## Table 3: Verification Transitions (`combined`)",
            "",
            "| Transition | `W->C` | `C->W` | `W->W` | `C->C` | `net_gain` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for label, t in verif_table["transitions"].items():
        ng = f"{t['net_gain']:+.3f}" if t["net_gain"] is not None else "pending"
        md.append(
            f"| `{label}` | {t['wrong_to_correct']} | {t['correct_to_wrong']} | "
            f"{t['wrong_to_wrong']} | {t['correct_to_correct']} | `{ng}` |"
        )

    if probe_reports:
        md.extend(
            [
                "",
                "## Table 4: Untouched Full-Doc Rule Probes (`train-208`, `train-1313`, `train-1824`)",
                "",
                "| Probe Arm | Evaluated | Decision Matches | Neg-Ctrl Preserved | Mutable Compliant | Accepted Edits | Planner->Reader Expanded | All Structural Pass |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for arm_lbl, pr in probe_reports.items():
            md.append(
                f"| `{arm_lbl}` | {pr['evaluated_cases']}/{pr['planned_cases']} | {pr['decision_matches']}/{pr['planned_cases']} | "
                f"{pr['negative_control']['preserved_and_compliant']}/{pr['negative_control']['evaluated']} | "
                f"{pr['mutable_probes']['structurally_compliant']}/{pr['mutable_probes']['evaluated']} | "
                f"{pr['mutable_probes']['cases_with_accepted_edit']} | {pr['planner_to_reader_expanded_cases']} | "
                f"`{pr['all_structural_checks_passed']}` |"
            )

    return payload, "\n".join(md) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_orc = sub.add_parser("export-oracle", help="Export C-approved ORACLE_TSV from approvals.json")
    p_orc.add_argument("--key", type=Path, required=True)
    p_orc.add_argument("--approvals", type=Path, required=True)
    p_orc.add_argument("--out", type=Path, required=True)
    p_orc.add_argument("--split", default="test")

    p_rem = sub.add_parser("remap-rubrics", help="Remap permuted variant span IDs in draft references.jsonl")
    p_rem.add_argument("--key", type=Path, required=True)
    p_rem.add_argument("--cases", type=Path, required=True)
    p_rem.add_argument("--pools", type=Path, required=True)
    p_rem.add_argument("--in-refs", type=Path, required=True)
    p_rem.add_argument("--out-refs", type=Path, required=True)

    p_sum = sub.add_parser("summarize", help="Generate unified Table 1/1b/2/3/4 Markdown + JSON summaries")
    p_sum.add_argument("--key", type=Path, required=True)
    p_sum.add_argument("--approvals", type=Path, required=True)
    p_sum.add_argument("--ratings", type=Path, required=True)
    p_sum.add_argument("--main-arm", type=Path, required=True)
    p_sum.add_argument("--no-gap-arm", type=Path, default=None)
    p_sum.add_argument("--oracle-arm", type=Path, default=None)
    p_sum.add_argument("--probes-key", type=Path, default=None)
    p_sum.add_argument("--probes-revoke-arm", type=Path, default=None)
    p_sum.add_argument("--probes-edit-arm", type=Path, default=None)
    p_sum.add_argument("--out-md", type=Path, required=True)
    p_sum.add_argument("--out-json", type=Path, required=True)
    p_sum.add_argument("--split", default="test")
    p_sum.add_argument("--bootstrap", type=int, default=1000)
    p_sum.add_argument("--seed", type=int, default=1011)

    args = parser.parse_args()
    if args.cmd == "export-oracle":
        print(json.dumps(export_oracle_tsv(args.key, args.approvals, args.out, split=args.split), indent=2))
    elif args.cmd == "remap-rubrics":
        print(json.dumps(remap_rubrics_file(args.key, args.cases, args.pools, args.in_refs, args.out_refs), indent=2))
    else:
        payload, md = summarize_results(
            key_path=args.key,
            approvals_path=args.approvals,
            ratings_path=args.ratings,
            main_arm=args.main_arm,
            no_gap_arm=args.no_gap_arm,
            oracle_arm=args.oracle_arm,
            probes_key=args.probes_key,
            probes_revoke_arm=args.probes_revoke_arm,
            probes_edit_arm=args.probes_edit_arm,
            split=args.split,
            bootstrap=args.bootstrap,
            seed=args.seed,
        )
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"out_md": str(args.out_md), "out_json": str(args.out_json)}, indent=2))


if __name__ == "__main__":
    main()
