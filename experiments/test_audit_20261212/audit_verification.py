"""Offline post hoc comparison of the frozen reader, verified output and checklist.
Run from the repository with ./.venv-flash/bin/python -B. Writes JSON to stdout only.
"""

import sys
from pathlib import Path
from collections import Counter
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_luna_results import A, MAIN, SELECT, O, verify, read, rows, require, score


def audit():
    grades, _, sha, _ = verify()
    require(
        sha == read(Path(__file__).with_name("audit.json"))["archive_sha256"],
        "unrecognized Test result",
    )
    fam = sorted(
        read(ROOT / "step2/preview_test/owner/key.json"), key=lambda x: x["qid"]
    )
    files = [read(p) for p in (A / MAIN / "attempts").glob("*.json")]
    diag = {(r["case_id"], r["method"]): r for r in files if r["repair_mode"] == "none"}
    traces = {r["key"]: r["data"] for r in rows(A / MAIN / "stage3_walker.jsonl")}
    sel = {}
    for arm in (MAIN, SELECT):
        for path in (A / arm / "attempts").glob("*.json"):
            r = read(path)
            if r["method"] == "combined" and r["repair_mode"] == "selector":
                sel[arm, r["case_id"]] = r

    def rating(r, d):
        return grades[score.digest([r["run_id"], r["case_id"], "diagnosis", None, d])]

    def outcome(r, d):
        g = rating(r, d)
        if d["decision"] == "ANSWER":
            return (
                "pass"
                if g["decision_correct"]
                and g["answer_correct"]
                and g["answer_supported"]
                else "failed_answer"
            )
        if not g["decision_correct"]:
            return "false_abstention"
        if g["gap_coverage"] != "complete":
            return "incomplete_gap"
        return "extra_requests" if g["extra_gap_requests"] else "pass"

    def repair(f, arm, cid):
        r = sel[arm, cid]
        require(r["stages"]["repair"]["status"] == "VALID", "incomplete repair")
        opt = r["selection"]
        d = r["repair"]
        g = grades[score.digest([r["run_id"], cid, "repair", opt, d])]
        hit = opt == f["positive"]
        return [
            int(hit),
            int(
                hit
                and d["decision"] == "ANSWER"
                and g["answer_correct"]
                and g["answer_supported"]
            ),
        ]

    stages = {}
    for stage in ("planner", "reader", "walker", "reread"):
        calls = [
            c
            for r in diag.values()
            if r["method"] == "combined"
            for c in r["calls"]
            if c["stage"] == stage
        ]
        stages[stage] = dict(
            logical_calls=len(calls),
            logical_tokens=sum(c["usage"]["total_tokens"] for c in calls),
            cached=sum(c["cached"] for c in calls),
        )
    table = []
    for idx, f in enumerate(fam, 1):
        for cond, cid in f["case_ids"].items():
            r = diag[cid, "combined"]
            s = diag[cid, "structured"]
            row = dict(
                family=idx,
                condition=cond,
                case_id=cid,
                structured=outcome(s, s["diagnosis"]),
            )
            table.append(row)
            if r["attempt_status"] != "VALID":
                row.update(status="execution_error")
                continue
            t = traces[r["run_id"]]
            a, b = t["initial"], t["before_reread"]
            require(b == r["diagnosis"], "reread change")
            row.update(
                status="valid",
                reader=outcome(r, a),
                walker=outcome(r, b),
                changed=a != b,
                actions=[v["action"] for ch in t["checks"] for v in ch["actions"]],
                decision_change=a["decision"] + " -> " + b["decision"],
                reread=bool(t["reread"]),
            )
            if cond == "incomplete":
                x, y = repair(f, SELECT, cid), repair(f, MAIN, cid)
                row.update(selection_delta=y[0] - x[0], recovery_delta=y[1] - x[1])
    valid = [r for r in table if r["status"] == "valid"]
    fixes = [r for r in valid if r["reader"] != "pass" and r["walker"] == "pass"]
    require(
        len(table) == 48
        and len(valid) == 47
        and len(fixes) == 9
        and not any(r["reader"] == "pass" and r["walker"] != "pass" for r in valid),
        "flow mismatch",
    )
    groups = {}
    for cond in fam[0]["case_ids"]:
        cases = [r for r in valid if r["condition"] == cond]
        groups[cond] = dict(
            observed=len(cases),
            reader_pass=sum(r["reader"] == "pass" for r in cases),
            walker_pass=sum(r["walker"] == "pass" for r in cases),
            errors_corrected=sum(r in fixes for r in cases),
            structured_pass_on_same_cases=sum(r["structured"] == "pass" for r in cases),
            withdrawals=sum(r["decision_change"] == "ANSWER -> ABSTAIN" for r in cases),
        )
    split = {}
    for changed in (True, False):
        sub = [
            r
            for r in valid
            if r["condition"] == "incomplete" and r["changed"] == changed
        ]
        split["changed" if changed else "unchanged"] = dict(
            n=len(sub),
            selection=Counter(r["selection_delta"] for r in sub),
            recovery=Counter(r["recovery_delta"] for r in sub),
        )
    return dict(
        label="Post hoc, descriptive only. No alternative selector run on Reader reports.",
        archive_sha256=sha,
        groups=groups,
        logical_usage=stages,
        corrected_families=len({r["family"] for r in fixes}),
        fixes_by_checklist_outcome=Counter(r["structured"] for r in fixes),
        fixes_by_action=Counter(a for r in fixes for a in r["actions"]),
        changed_reports_vs_paired_outcomes=split,
        trajectory_rows=table,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
