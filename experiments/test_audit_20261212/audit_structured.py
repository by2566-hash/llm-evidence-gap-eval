"""Post hoc diagnostic audit. Read sealed inputs and raw replies, emit JSON on stdout."""

from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_luna_results import MAIN, O, read, require, score, verify  # noqa: E402
from src.pipeline import Checklist  # noqa: E402

MEMO = ROOT / "experiments/structured_repair_dev/HANDOFF_AUDIT_20261212.json"
HERE = Path(__file__).resolve().parent
SUFFICIENT = ("complete", "repair-correct")
CONDITIONS = (*SUFFICIENT, "incomplete", "repair-ineffective")
# Added after inspecting checklist claims, explanation, visible spans and rubric.
# Descriptions below are audit annotations, never substituted for frozen grades.
NOTES = {
    (1, "incomplete"): (
        "unsupported_answer",
        "mother vs mother-in-law; explanation contradicts submitted answer",
    ),
    (2, "complete"): (
        "correct_unsupported",
        "missing P4.S1 in both checklist and citations",
    ),
    (2, "repair-correct"): (
        "correct_unsupported",
        "missing P11.S1 in both checklist and citations",
    ),
    (4, "incomplete"): ("complete_extra", "capital status in evidence_needed"),
    (4, "repair-ineffective"): (
        "complete_extra",
        "capital status in first route; second route may suffice",
    ),
    (12, "complete"): (
        "false_abstention",
        "one generation too far after supporting requested relationship",
    ),
    (12, "repair-correct"): (
        "false_abstention",
        "P7.S1 parallel kinship statement not used",
    ),
    (12, "repair-ineffective"): (
        "complete_extra",
        "additional generation in gaps, absent from gap_detail",
    ),
}


def classify(sufficient, d, g):
    ans = d["decision"] == "ANSWER"
    require(g["decision_correct"] is (ans == sufficient), "decision disagreement")
    if sufficient:
        if not ans:
            return "false_abstention"
        if g["answer_correct"] is not True:
            return "incorrect_answer"
        return "pass" if g["answer_supported"] else "correct_unsupported"
    if ans:
        require(g["answer_supported"] is False, "unsupported expected")
        return "unsupported_answer"
    if g["gap_coverage"] != "complete":
        return "incomplete_report"
    require(type(g["extra_gap_requests"]) is bool, "missing extra field")
    return "complete_extra" if g["extra_gap_requests"] else "pass"


def audit():
    memo = read(MEMO)
    for file, h in memo["archives"].items():
        require(score.sha(ROOT / file) == h, file)
    changed = [f for f, h in memo["sources"].items() if score.sha(ROOT / f) != h]
    require(
        set(changed) <= {"experiments/structured_repair_dev/RESEARCH_LINE_20261212.md"},
        "handoff source changed",
    )
    grades, _, sha, _ = verify()
    require(
        sha == read(HERE / "audit.json")["archive_sha256"], "unexpected results archive"
    )
    _, materials, mapping, _, cal = score.preflight()
    require(
        score.digest(mapping) == memo["grading"]["key_to_body_digest_or_null_sha256"],
        "handoff grading map",
    )
    families = sorted(
        read(ROOT / "step2/preview_test/owner/key.json"), key=lambda f: f["qid"]
    )
    require(
        len(families) == 12
        and len({c for f in families for c in f["case_ids"].values()}) == 48,
        "family coverage",
    )
    summary = read(O / "summary.json")["table1_main"]["arms"]["structured"]["metrics"]
    base = f"runs/frozen_test_v4pro/arms/{MAIN}/"

    def stages(z, name):
        result = {}
        for row in z.read(base + name + ".jsonl").splitlines():
            v = json.loads(row)
            key = v["key"]
            require(
                key not in result
                and v["sha256"] == score.digest([name, key, v["data"]]),
                "stage mismatch",
            )
            result[key] = v["data"]
        return result

    with ZipFile(score.TRACK2) as z:
        all_jobs = [
            json.loads(z.read(n))
            for n in z.namelist()
            if n.startswith(base + "attempts/") and n.endswith(".json")
        ]
        jobs = [r for r in all_jobs if r["method"] == "structured"]
        ds = {r["case_id"]: r for r in jobs if r["repair_mode"] == "none"}
        sel = {r["case_id"]: r for r in jobs if r["repair_mode"] == "selector"}
        require(len(jobs) == 60 and len(ds) == 48 and len(sel) == 12, "tasks")
        checks = stages(z, "stage3_walker")
        sealed = stages(z, "stage4_sealed")
        raw = z.read(base + "cache.db")
        require(
            not any(n.startswith(base + "cache.db-") for n in z.namelist()),
            "WAL not merged",
        )
    items = []
    downstream = []
    with closing(sqlite3.connect(":memory:")) as db:
        # Change WAL mode in this memory copy only, never open the source DB for writing.
        db.deserialize(raw[:18] + b"\x01\x01" + raw[20:])
        db.execute("PRAGMA query_only=ON")
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "cache")
        for i, f in enumerate(families, 1):
            for cond in CONDITIONS:
                cid = f["case_ids"][cond]
                r = ds[cid]
                run = r["run_id"]
                d = r["diagnosis"]
                require(
                    r["attempt_status"] == "VALID" and len(r["calls"]) == 1, "status"
                )
                c = r["calls"][0]
                require(c["stage"] == "structured", "arm")
                reply = json.loads(
                    db.execute(
                        "SELECT reply FROM cache WHERE key=?", (c["key"],)
                    ).fetchone()[0]
                )
                full = Checklist.model_validate_json(reply["text"]).model_dump(
                    mode="json"
                )
                k = score.digest([run, cid, "diagnosis", None, d])
                case, cand, ref = materials[k]
                require(
                    checks[run] == full
                    and full["diagnosis"] == d == cand.model_dump(mode="json"),
                    "raw checklist mismatch",
                )
                require(
                    sealed[run]
                    == dict(
                        case_sha256=score.digest(case), method="structured", diagnosis=d
                    ),
                    "seal",
                )
                sufficient = cond in SUFFICIENT
                require(
                    ref.expected_action == ("ANSWER" if sufficient else "ABSTAIN"),
                    "condition",
                )
                g = grades[k]
                label = classify(sufficient, d, g)
                expected, note = NOTES.get((i, cond), ("pass", None))
                require(label == expected, "review annotations need updating")
                items.append(
                    dict(
                        family=i,
                        condition=cond,
                        case_id=cid,
                        raw_request=c["key"],
                        rating_key=k,
                        route="semantic" if mapping[k] else "deterministic",
                        decision=d["decision"],
                        result=label,
                        posthoc_note=note,
                        fields={x: y for x, y in g.items() if x != "justification"},
                    )
                )
                if cond == "incomplete":
                    x = sel[cid]
                    require(x["run_id"] == run, "repair path")
                    hit = x["selection"] == f["positive"]
                    y = x.get("repair")
                    recovered = False
                    if hit and y and y["decision"] == "ANSWER":
                        grade = grades[
                            score.digest([run, cid, "repair", x["selection"], y])
                        ]
                        recovered = bool(
                            grade["answer_correct"] and grade["answer_supported"]
                        )
                    downstream.append(
                        dict(
                            family=i,
                            diagnosis=label,
                            hit=hit,
                            repair_status=x["stages"]["repair"]["status"],
                            recovered=recovered,
                        )
                    )
    by_condition = {
        c: Counter(x["result"] for x in items if x["condition"] == c)
        for c in CONDITIONS
    }
    failed = Counter(x["family"] for x in items if x["result"] != "pass")
    missing = [r for r in items if r["condition"] not in SUFFICIENT]
    require(
        len({r["rating_key"] for r in items})
        == len({r["raw_request"] for r in items})
        == 48,
        "duplicate",
    )
    checks = {
        "coverage": (sum(r["decision"] == "ANSWER" for r in items), 48),
        "gap_id_recall": (
            sum(r["fields"]["gap_coverage"] == "complete" for r in missing),
            24,
        ),
        "gap_id_strict": (sum(r["result"] == "pass" for r in missing), 24),
        "gap_id_strict_incomplete": (by_condition["incomplete"]["pass"], 12),
        "unsupported_all": (
            sum(r["fields"]["answer_supported"] is False for r in items),
            48,
        ),
        "selection_accuracy": (sum(r["hit"] for r in downstream), 12),
        "supported_recovery_selector": (sum(r["recovered"] for r in downstream), 12),
    }
    for k, (num, den) in checks.items():
        s = summary[k]
        require(
            (s["numerator_confirmed"], s["denominator"], s["pending"]) == (num, den, 0),
            k,
        )
    return dict(
        scope="Post hoc composite. Frozen conditional Luna A grades. Mechanism notes are non-blind.",
        archive_sha256=sha,
        handoff_source_differences=changed,
        grading_map_sha256=score.digest(mapping),
        frozen_counts=checks,
        composite=Counter(r["result"] for r in items),
        by_condition=by_condition,
        grade_routes=Counter(r["route"] for r in items),
        failures_per_family=failed,
        calibration_kappa={
            k: cal["fields"][k]["cohens_kappa"]
            for k in ("gap_coverage", "extra_gap_requests")
        },
        selection_on_original_incomplete=downstream,
        diagnoses=items,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
