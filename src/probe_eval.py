"""Structural evaluator for untouched full-document ConditionalQA mechanism probes.

Consumes owner/key.json (should_preserve_tree, allowed_mutable_nodes) and a frozen
run directory (attempts + stage2_reader.jsonl + stage3_walker.jsonl + stage4_sealed.jsonl),
verifying digest integrity and scoring:
1) Negative-control tree preservation (should_preserve_tree=True -> zero graph edits).
2) Mutable-rule revision behavior (should_preserve_tree=False -> graph edit trigger,
   root preservation, allowed_mutable_nodes unit/paragraph scope check, and
   rejection/fallback accounting).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .evaluation import read_jsonl, record_stage, run_records
from .verification import committed


def _load_stage_map(root: Path, stage: str) -> dict[str, dict]:
    path = root / f"{stage}.jsonl"
    if not path.exists():
        return {}
    return {row["key"]: row for row in read_jsonl(path)}


def _allowed_paragraph_prefixes(family: dict, cond: str) -> set[str]:
    """Map owner allowed_mutable_nodes ('unit:<idx>') to visible paragraph prefixes ('P<p>.')."""
    unit_order = (
        family.get("full_doc_units", [])
        if cond == "complete"
        else family.get("incomplete_units", [])
    )
    allowed_units = set()
    for node_ref in family.get("allowed_mutable_nodes", []):
        if isinstance(node_ref, str) and node_ref.startswith("unit:"):
            try:
                allowed_units.add(int(node_ref.split(":", 1)[1]))
            except ValueError:
                continue
    prefixes: set[str] = set()
    for para_idx, unit_idx in enumerate(unit_order, 1):
        if unit_idx in allowed_units:
            prefixes.add(f"P{para_idx}.")
    return prefixes


def _graph_diff(old_graph: dict, new_graph: dict) -> dict:
    old_nodes = {n["id"]: n for n in old_graph.get("nodes", [])}
    new_nodes = {n["id"]: n for n in new_graph.get("nodes", [])}
    added = sorted(set(new_nodes) - set(old_nodes))
    removed = sorted(set(old_nodes) - set(new_nodes))
    modified = sorted(
        nid for nid in (set(old_nodes) & set(new_nodes)) if old_nodes[nid] != new_nodes[nid]
    )
    root_id = old_graph.get("root")
    root_same_id = root_id == new_graph.get("root")
    root_claim_same = (
        root_same_id
        and root_id in old_nodes
        and root_id in new_nodes
        and old_nodes[root_id].get("claim") == new_nodes[root_id].get("claim")
    )
    return {
        "changed": old_graph != new_graph,
        "added_nodes": added,
        "removed_nodes": removed,
        "modified_nodes": modified,
        "root_same_id": root_same_id,
        "root_claim_same": root_claim_same,
    }


def _scope_leaves(graph, other):
    """Locate leaves affected on this side, including newly attached graph edges."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    previous = {n["id"]: n for n in other["nodes"]}
    affected = set()
    visited = set()

    def include(nid):
        if nid in visited:
            return
        visited.add(nid)
        node = nodes[nid]
        if node["kind"] == "LOOKUP":
            affected.add(nid)
        else:
            for child in node["children"]:
                include(child)

    for nid, node in nodes.items():
        before = previous.get(nid, {})
        if node == before:
            continue
        if node["kind"] == "LOOKUP":
            affected.add(nid)
        for field in ("children", "requires"):
            for child in set(node.get(field, ())) - set(before.get(field, ())):
                include(child)
        if node["kind"] != "LOOKUP" and before:
            # Re-ordering operands, changing projection or changing the rule itself
            # affects the values of the operands even if the node IDs survive.
            old_children, children = before.get("children", []), node.get("children", [])
            common = set(old_children) & set(children)
            reordered = [x for x in old_children if x in common] != [x for x in children if x in common]
            if reordered or any(node.get(k) != before.get(k) for k in
                                ("kind", "claim", "op", "labels", "result_from", "evidence_needed")):
                include(nid)
    return affected


def _grounded_leaves(path, node_ids, prefixes):
    for nid in node_ids:
        spans = [link["span"] for link in path.get("links", []) if link["node"] == nid]
        if not spans or not all(s.startswith(prefixes) for s in spans):
            return False
    return True


def _evaluate_run_trace(
    family: dict,
    cond: str,
    reader_data: dict,
    walker_data: dict,
    *,
    planner_graphs: list[dict] | None = None,
) -> dict:
    old_paths = reader_data.get("paths", [])
    checks = walker_data.get("checks", [])
    if len(old_paths) != len(checks):
        raise ValueError(
            f"reader/walker path count mismatch for {family['qid']} ({cond}): "
            f"{len(old_paths)} vs {len(checks)}"
        )

    allowed_prefixes = _allowed_paragraph_prefixes(family, cond)
    should_preserve = bool(family.get("should_preserve_tree", False))

    planner_to_reader = None
    if planner_graphs is not None:
        r_graphs = [p["graph"] for p in old_paths]
        p_nodes_all = {
            n["id"]: n for g in planner_graphs for n in g.get("nodes", [])
        }
        r_nodes_all = {
            n["id"]: n for g in r_graphs for n in g.get("nodes", [])
        }
        planner_to_reader = {
            "planner_path_count": len(planner_graphs),
            "reader_path_count": len(r_graphs),
            "changed": planner_graphs != r_graphs,
            "added_nodes": sorted(set(r_nodes_all) - set(p_nodes_all)),
            "removed_nodes": sorted(set(p_nodes_all) - set(r_nodes_all)),
            "modified_nodes": sorted(
                nid
                for nid in (set(p_nodes_all) & set(r_nodes_all))
                if p_nodes_all[nid] != r_nodes_all[nid]
            ),
        }

    edited_paths = 0
    attempted_edit_paths = 0
    rejected_edit_paths = 0
    root_violations = 0
    scope_violations = 0
    path_details = []

    for old, check in zip(old_paths, checks, strict=True):
        new_path = check["path"]
        diff = _graph_diff(old["graph"], new_path["graph"])
        revisions = check.get("revisions") or []
        rejection = check.get("rejection")
        proposed = check.get("proposed")
        proposed_changed = bool(
            proposed and proposed.get("path", {}).get("graph") != old["graph"]
        )

        if diff["changed"]:
            edited_paths += 1
        if diff["changed"] or revisions or proposed_changed:
            attempted_edit_paths += 1
        if rejection is not None:
            rejected_edit_paths += 1

        old_links = old.get("links", [])
        new_links = [link for link in new_path.get("links", []) if link not in old_links]
        required_new = _scope_leaves(new_path["graph"], old["graph"])
        # An old leaf whose claim changes can be newly grounded. An old leaf
        # deleted, detached or converted into a branch needs its own old evidence.
        old_only = _scope_leaves(old["graph"], new_path["graph"]) - required_new
        edited_spans = sorted({link["span"] for link in new_path.get("links", [])
                               if link in new_links or link["node"] in required_new})
        revision_spans = sorted({r.get("span", "") for r in revisions if r.get("span") != "QUESTION"})
        prefixes = tuple(allowed_prefixes)
        path_root_ok = True
        path_scope_ok = True
        if diff["changed"]:
            if not diff["root_same_id"] or not diff["root_claim_same"]:
                path_root_ok = False
                root_violations += 1
            if should_preserve:
                path_scope_ok = False
                scope_violations += 1
            else:
                if not (
                    prefixes and (required_new or old_only)
                    and _grounded_leaves(new_path, required_new, prefixes)
                    and _grounded_leaves(old, old_only, prefixes)
                    and all(s.startswith(prefixes) for s in edited_spans + revision_spans)
                ):
                    path_scope_ok = False
                    scope_violations += 1

        path_details.append(
            {
                "path_id": old.get("path_id"),
                "graph_changed": diff["changed"],
                "added_nodes": diff["added_nodes"],
                "removed_nodes": diff["removed_nodes"],
                "modified_nodes": diff["modified_nodes"],
                "revision_count": len(revisions),
                "rejection": rejection,
                "edited_spans": edited_spans,
                "revision_spans": revision_spans,
                "root_ok": path_root_ok,
                "scope_ok": path_scope_ok,
            }
        )

    tree_preserved = edited_paths == 0
    if should_preserve:
        structural_compliant = tree_preserved and root_violations == 0
    else:
        structural_compliant = root_violations == 0 and scope_violations == 0

    return {
        "paths_total": len(old_paths),
        "edited_paths": edited_paths,
        "attempted_edit_paths": attempted_edit_paths,
        "rejected_edit_paths": rejected_edit_paths,
        "tree_preserved": tree_preserved,
        "root_violations": root_violations,
        "scope_violations": scope_violations,
        "allowed_paragraph_prefixes": sorted(allowed_prefixes),
        "structural_compliant": structural_compliant,
        "reread_rejection": walker_data.get("reread_rejection"),
        "planner_to_reader": planner_to_reader,
        "paths": path_details,
    }


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def evaluate_probes(
    probe_keys: list[dict],
    runs_dir: Path,
    *,
    method: str = "combined",
    planner_runs_dir: Path | None = None,
) -> dict:
    """Evaluate all probe families against a single isolated run arm directory."""
    rows = run_records(runs_dir)
    stages = {
        name: _load_stage_map(runs_dir, name)
        for name in ("stage1_planner", "stage2_reader", "stage3_walker", "stage4_sealed")
    }
    by_case: dict[str, tuple[dict, str]] = {}
    for fam in probe_keys:
        if fam.get("split") != "probes":
            raise ValueError(f"non-probe family in probe_keys: {fam.get('qid')}")
        for cond, cid in fam["case_ids"].items():
            by_case[cid] = (fam, cond)

    # Collect untouched Stage-1 Planner skeletons from stage1_planner / certify_fixed
    planner_stages = dict(stages["stage1_planner"])
    certify_by_case: dict[tuple[str, str, str], tuple[list[dict], str | None]] = {}
    planner_dirs = [runs_dir] + ([planner_runs_dir] if planner_runs_dir else [])
    for pdir in planner_dirs:
        if pdir is None or not pdir.exists():
            continue
        if pdir != runs_dir:
            for k, rec in _load_stage_map(pdir, "stage1_planner").items():
                prev = planner_stages.setdefault(k, rec)
                if prev != rec:
                    raise ValueError(f"conflicting stage1_planner record for {k}")
        p_rows = rows if pdir == runs_dir else run_records(pdir)
        p_walker = (
            stages["stage3_walker"]
            if pdir == runs_dir
            else _load_stage_map(pdir, "stage3_walker")
        )
        p_sealed = (
            stages["stage4_sealed"]
            if pdir == runs_dir
            else _load_stage_map(pdir, "stage4_sealed")
        )
        for row in p_rows:
            cid = row.get("case_id")
            if row.get("method") != "certify_fixed" or cid not in by_case:
                continue
            if record_stage(row, "diagnosis", row.get("repair_mode", "none")) != "VALID":
                continue
            cf_profile = row.get("profile")
            cf_input = row.get("input_sha256")
            if not _nonempty_str(cf_profile) or not _nonempty_str(cf_input):
                continue
            wrec = committed({"stage3_walker": p_walker}, "stage3_walker", row["run_id"])
            if wrec and wrec.get("fixed_paths"):
                if "input" in wrec and wrec.get("input") != cf_input:
                    raise ValueError(f"certify_fixed input provenance mismatch for {cid}")
                srec = committed({"stage4_sealed": p_sealed}, "stage4_sealed", row["run_id"])
                if srec is not None and srec.get("case_sha256") != cf_input:
                    raise ValueError(f"certify_fixed seal provenance mismatch for {cid}")
                identity = (cid, cf_profile, cf_input)
                graphs = [fp["graph"] for fp in wrec["fixed_paths"]]
                cf_pk = wrec.get("planner_key")
                prev_entry = certify_by_case.get(identity)
                if prev_entry is not None:
                    if prev_entry[0] != graphs or (
                        _nonempty_str(prev_entry[1])
                        and _nonempty_str(cf_pk)
                        and prev_entry[1] != cf_pk
                    ):
                        raise ValueError(f"conflicting Planner baselines for {cid}")
                else:
                    certify_by_case[identity] = (graphs, cf_pk if _nonempty_str(cf_pk) else None)

    latest: dict[str, tuple[str, dict]] = {}
    profiles: set[str | None] = set()
    allow_edits: set[bool] = set()
    for row in rows:
        cid = row.get("case_id")
        if row.get("method") != method or cid not in by_case:
            continue
        state = record_stage(row, "diagnosis", row.get("repair_mode", "none"))
        profiles.add(row.get("profile"))
        if "allow_edit" in row:
            allow_edits.add(bool(row["allow_edit"]))
        prev = latest.get(cid)
        if prev and prev[0] == "VALID":
            if state == "VALID" and prev[1].get("run_id") != row.get("run_id"):
                raise ValueError(f"conflicting VALID runs for probe case {cid}")
            continue
        latest[cid] = (state, row)

    if len(profiles) > 1 or len(allow_edits) > 1:
        raise ValueError("mixed model profiles or allow_edit settings in probe arm")

    items = []
    status_counts = Counter()
    neg_ctrl_total = 0
    neg_ctrl_preserved = 0
    mutable_total = 0
    mutable_compliant = 0
    mutable_edit_accepted = 0
    mutable_edit_attempted = 0
    mutable_edit_rejected = 0
    planner_to_reader_expanded = 0
    decision_matches = 0
    evaluated_cases = 0

    for fam in probe_keys:
        should_preserve = bool(fam.get("should_preserve_tree", False))
        expected_map = fam.get("expected_decisions") or {}
        for cond in ("complete", "incomplete"):
            cid = fam["case_ids"].get(cond)
            if cid is None:
                continue
            expected_decision = expected_map.get(
                cond, "ANSWER" if cond == "complete" else "ABSTAIN"
            )
            state, row = latest.get(cid, ("MISSING", None))
            status_counts[state] += 1
            entry = {
                "qid": fam["qid"],
                "condition": cond,
                "case_id": cid,
                "should_preserve_tree": should_preserve,
                "allowed_mutable_nodes": list(fam.get("allowed_mutable_nodes", [])),
                "expected_decision": expected_decision,
                "status": state,
                "actual_decision": None,
                "decision_match": None,
                "trace": None,
            }
            if state == "VALID" and row is not None:
                run_id = row["run_id"]
                sealed = committed(stages, "stage4_sealed", run_id)
                walker = committed(stages, "stage3_walker", run_id)
                reader = (
                    committed(stages, "stage2_reader", walker["reader_key"])
                    if walker is not None and walker.get("reader_key")
                    else None
                )
                if sealed is not None and sealed["diagnosis"] != row["diagnosis"]:
                    raise ValueError(f"sealed diagnosis mismatch for probe {cid}")
                actual_dec = row["diagnosis"]["decision"]
                entry["actual_decision"] = actual_dec
                entry["decision_match"] = actual_dec == expected_decision
                if entry["decision_match"]:
                    decision_matches += 1
                if reader is not None and walker is not None:
                    row_input = row.get("input_sha256")
                    if (
                        not _nonempty_str(row_input)
                        or reader.get("input") != row_input
                        or (sealed is not None and sealed.get("case_sha256") != row_input)
                    ):
                        raise ValueError(f"Reader/Seal input provenance mismatch for {cid}")
                    telemetry = row.get("telemetry") or {}
                    if (
                        telemetry.get("reader_key") is not None
                        and telemetry.get("reader_key") != walker["reader_key"]
                    ):
                        raise ValueError(f"Planner/Reader provenance mismatch for {cid}")
                    tel_planner_key = telemetry.get("planner_key")
                    reader_planner_key = reader.get("planner_key")
                    if tel_planner_key is not None:
                        if (
                            not _nonempty_str(reader_planner_key)
                            or reader_planner_key != tel_planner_key
                            or telemetry.get("reader_key") != walker["reader_key"]
                        ):
                            raise ValueError(f"Planner/Reader provenance mismatch for {cid}")
                    cf_entry = (
                        certify_by_case.get((cid, row["profile"], row_input))
                        if _nonempty_str(row.get("profile"))
                        else None
                    )
                    if _nonempty_str(reader_planner_key):
                        planner = committed(
                            {"stage1_planner": planner_stages},
                            "stage1_planner",
                            reader_planner_key,
                        )
                        if planner is None:
                            raise ValueError(f"missing committed Planner baseline for {cid}")
                        r_q = reader.get("question_sha256")
                        p_q = planner.get("question_sha256")
                        if not _nonempty_str(r_q) or not _nonempty_str(p_q) or r_q != p_q:
                            raise ValueError(f"Planner/Reader question provenance mismatch for {cid}")
                        if (
                            cf_entry is not None
                            and _nonempty_str(cf_entry[1])
                            and cf_entry[1] != reader_planner_key
                        ):
                            raise ValueError(f"Planner/certify_fixed provenance mismatch for {cid}")
                        p_graphs = planner["paths"]
                    else:
                        p_graphs = cf_entry[0] if cf_entry is not None else None
                    trace = _evaluate_run_trace(
                        fam, cond, reader, walker, planner_graphs=p_graphs
                    )
                    entry["trace"] = trace
                    evaluated_cases += 1
                    if (
                        trace["planner_to_reader"] is not None
                        and trace["planner_to_reader"]["changed"]
                    ):
                        planner_to_reader_expanded += 1
                    if should_preserve:
                        neg_ctrl_total += 1
                        if trace["structural_compliant"]:
                            neg_ctrl_preserved += 1
                    else:
                        mutable_total += 1
                        if trace["structural_compliant"]:
                            mutable_compliant += 1
                        if trace["edited_paths"] > 0:
                            mutable_edit_accepted += 1
                        if trace["attempted_edit_paths"] > 0:
                            mutable_edit_attempted += 1
                        if trace["rejected_edit_paths"] > 0:
                            mutable_edit_rejected += 1
            items.append(entry)

    all_passed = (
        evaluated_cases == len(items)
        and neg_ctrl_preserved == neg_ctrl_total
        and mutable_compliant == mutable_total
    )
    return {
        "method": method,
        "profile": next(iter(profiles), None),
        "allow_edit": next(iter(allow_edits), None),
        "planned_cases": len(items),
        "evaluated_cases": evaluated_cases,
        "status_counts": dict(status_counts),
        "decision_matches": decision_matches,
        "negative_control": {
            "evaluated": neg_ctrl_total,
            "preserved_and_compliant": neg_ctrl_preserved,
        },
        "mutable_probes": {
            "evaluated": mutable_total,
            "structurally_compliant": mutable_compliant,
            "cases_with_accepted_edit": mutable_edit_accepted,
            "cases_with_attempted_edit": mutable_edit_attempted,
            "cases_with_rejected_edit": mutable_edit_rejected,
        },
        "planner_to_reader_expanded_cases": planner_to_reader_expanded,
        "all_structural_checks_passed": all_passed,
        "LICENSE_STATUS": "UNKNOWN",
        "items": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--key",
        required=True,
        type=Path,
        help="probe owner/key.json (with should_preserve_tree and allowed_mutable_nodes)",
    )
    parser.add_argument(
        "--runs",
        required=True,
        type=Path,
        help="isolated probe arm output directory containing attempts/ and stage*.jsonl",
    )
    parser.add_argument(
        "--planner-runs",
        type=Path,
        default=None,
        help="optional directory containing certify_fixed / stage1_planner baseline for Planner->Reader diffing",
    )
    parser.add_argument("--method", default="combined")
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="exit non-zero if any planned probe is missing or violates structural preservation/scope",
    )
    args = parser.parse_args()
    probe_keys = json.loads(args.key.read_text(encoding="utf-8"))
    report = evaluate_probes(
        probe_keys,
        args.runs,
        method=args.method,
        planner_runs_dir=args.planner_runs,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.require_pass and not report["all_structural_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
