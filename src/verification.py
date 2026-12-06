"""Measure verification changes on the same C-approved cases within one frozen method arm.

Generate --rating-requests, grade them with src.grading, then repeat with --ratings.
The verified output is correct only when the action matches the adjudicated reference
and the answer is correct and supported, or the necessary gap is complete with no extra
requirements. Report all four transition counts; net gain uses all planned cases.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .contracts import canonical, digest
from .evaluation import (
    Event,
    approved_families,
    arm_events,
    human_decisions,
    load_ratings,
    paired,
    read_jsonl,
    record_stage,
    run_records,
    score_arm,
)

PRE_SEAL_METRICS = (
    "gap_id_strict",
    "gap_id_strict_incomplete",
    "gap_id_recall",
    "coverage",
    "unsupported_all",
    "unsupported_given_answer",
    "unnecessary_abstention_complete",
    "unnecessary_abstention_repair_correct",
)


PHASES = {
    "identify_verify": (("identify_to_verify", "draft", "sealed"),),
    "combined": (
        ("reader_to_walker", "initial", "before_reread"),
        ("walker_to_seal", "before_reread", "sealed"),
        ("reader_to_seal", "initial", "sealed"),
    ),
}


def committed(stages, stage, run_id):
    record = stages.get(stage, {}).get(run_id)
    if record is None:
        return None
    data = record["data"]
    if record["key"] != run_id or record["sha256"] != digest([stage, run_id, data]):
        raise ValueError(f"invalid {stage} digest")
    return data


def correctness(job, expected, ratings):
    if job["candidate"]["decision"] != expected:
        return False
    grade = ratings.get(job["key"])
    if grade is None:
        return None
    if not grade.decision_correct:
        raise ValueError("rating disagrees with the adjudicated action")
    if expected == "ANSWER":
        if grade.answer_correct is None or grade.answer_supported is None:
            return None
        return grade.answer_correct and grade.answer_supported
    if grade.gap_coverage == "not_applicable" or grade.extra_gap_requests is None:
        return None
    return grade.gap_coverage == "complete" and not grade.extra_gap_requests


def verification(families, rows, stages, method, ratings):
    phases = PHASES[method]
    planned = {
        cid: f["expected"][cond]
        for f in families
        for cond, cid in f["case_ids"].items()
        if "diagnosis:" + cond in f["approved_uses"]
    }
    runs, profiles, attempts = {}, set(), Counter()
    for row in rows:
        cid = row["case_id"]
        if row["method"] != method or cid not in planned:
            continue
        state = record_stage(row, "diagnosis", row.get("repair_mode", "none"))
        profiles.add(row.get("profile"))
        attempts[state] += 1
        previous = runs.get(cid)
        if previous and previous[0] == "VALID":
            if state == "VALID" and any(
                row.get(k) != previous[1].get(k)
                for k in ("run_id", "input_sha256", "diagnosis")
            ):
                raise ValueError("conflicting successful verification attempts")
            continue
        runs[cid] = state, row
    if len(profiles) > 1:
        raise ValueError("mixed profiles; select one frozen arm")

    jobs, counts = {}, {label: Counter() for label, _, _ in phases}
    unresolved = {label: Counter() for label, _, _ in phases}
    run_statuses = Counter()
    reread_executed = 0
    for cid, expected in planned.items():
        state, row = runs.get(cid, ("MISSING", None))
        run_statuses[state] += 1
        phase_jobs = {}
        if state == "VALID":
            run_id = row["run_id"]
            sealed = committed(stages, "stage4_sealed", run_id)
            if sealed is not None:
                if (
                    sealed["method"] != method
                    or sealed["diagnosis"] != row["diagnosis"]
                    or row.get("input_sha256", sealed["case_sha256"])
                    != sealed["case_sha256"]
                ):
                    raise ValueError("attempt and sealed diagnosis disagree")
                candidates = {"sealed": sealed["diagnosis"]}
                if method == "identify_verify":
                    trace = committed(stages, "stage2_reader", run_id)
                    if trace is not None:
                        candidates["draft"] = trace["draft"]
                else:
                    trace = committed(stages, "stage3_walker", run_id)
                    if trace is not None:
                        candidates.update(
                            initial=trace["initial"],
                            before_reread=trace["before_reread"],
                        )
                        reread_executed += bool(trace["reread"])
                for phase, output in candidates.items():
                    key = digest([run_id, cid, "diagnosis", None, output])
                    job = dict(
                        key=key,
                        run_id=run_id,
                        case_id=cid,
                        stage="diagnosis",
                        option_id=None,
                        candidate=output,
                        input_sha256=sealed["case_sha256"],
                    )
                    phase_jobs[phase] = jobs[key] = job
        for label, before, after in phases:
            if state != "VALID":
                unresolved[label][
                    "missing_run" if state == "MISSING" else "failed_run"
                ] += 1
                continue
            if before not in phase_jobs or after not in phase_jobs:
                unresolved[label]["missing_trace"] += 1
                continue
            a, b = (
                correctness(phase_jobs[name], expected, ratings)
                for name in (before, after)
            )
            if a is None or b is None:
                unresolved[label]["missing_rating"] += 1
            else:
                counts[label][a, b] += 1
    tables = {}
    for label, cells in counts.items():
        n = len(planned)
        observed = sum(cells.values())
        tables[label] = dict(
            planned=n,
            evaluated=observed,
            unresolved=dict(unresolved[label]),
            wrong_to_wrong=cells[False, False],
            wrong_to_correct=cells[False, True],
            correct_to_wrong=cells[True, False],
            correct_to_correct=cells[True, True],
            net_gain=(cells[False, True] - cells[True, False]) / n
            if n and n == observed
            else None,
        )
    return dict(
        method=method,
        profile=next(iter(profiles), None),
        planned_run_statuses=dict(run_statuses),
        attempt_statuses=dict(attempts),
        reread_executed=reread_executed if method == "combined" else None,
        transitions=tables,
    ), jobs


def causal_ladder(
    families,
    groups,
    rows,
    stages,
    ratings,
    *,
    certify_rows=None,
    draws=1000,
    seed=1011,
):
    """Extract the 4-rung Pre-Seal causal ladder at $0 extra inference cost:
    certify_fixed -> reader_only (initial) -> reader_walker (before_reread) -> combined (sealed).
    Uses the exact same src.evaluation.score_arm / paired definitions on Pre-Seal Diagnosis metrics.
    """
    planned = {
        cid: f["expected"][cond]
        for f in families
        for cond, cid in f["case_ids"].items()
        if "diagnosis:" + cond in f["approved_uses"]
    }
    jobs, cf_jobs = {}, {}
    cf_source = rows if certify_rows is None else certify_rows
    cf_events, cf_attempts, cf_meta = arm_events(
        cf_source, "certify_fixed", families, cf_jobs
    )
    for k, j in cf_jobs.items():
        if j.get("stage") == "diagnosis":
            jobs[k] = j

    comb_runs, comb_profiles = {}, set()
    for row in rows:
        cid = row["case_id"]
        if row["method"] != "combined" or cid not in planned:
            continue
        state = record_stage(row, "diagnosis", row.get("repair_mode", "none"))
        comb_profiles.add(row.get("profile"))
        previous = comb_runs.get(cid)
        if previous and previous[0] == "VALID":
            if state == "VALID" and any(
                row.get(k) != previous[1].get(k)
                for k in ("run_id", "input_sha256", "diagnosis")
            ):
                raise ValueError("conflicting successful combined attempts")
            continue
        comb_runs[cid] = (state, row)
    if len(comb_profiles) > 1:
        raise ValueError("mixed profiles; select one frozen arm")
    comb_profile = next(iter(comb_profiles), None)
    if cf_events and comb_runs and (not comb_profile or cf_meta["profile"] != comb_profile):
        raise ValueError("causal ladder requires matching certify_fixed and combined profiles")

    rung_events = {
        "certify_fixed": (cf_events, cf_attempts, cf_meta),
        "reader_only": ({}, {}, {"profile": comb_profile, "with_gap": None, "allow_edit": None}),
        "reader_walker": ({}, {}, {"profile": comb_profile, "with_gap": None, "allow_edit": None}),
        "combined": ({}, {}, {"profile": comb_profile, "with_gap": None, "allow_edit": None}),
    }
    phase_map = (
        ("reader_only", "initial"),
        ("reader_walker", "before_reread"),
        ("combined", "sealed"),
    )
    for cid in planned:
        state, row = comb_runs.get(cid, ("MISSING", None))
        if state != "VALID":
            for rung, _ in phase_map:
                rung_events[rung][0][(cid, "diagnosis")] = Event(state)
            continue
        run_id = row["run_id"]
        sealed = committed(stages, "stage4_sealed", run_id)
        trace = committed(stages, "stage3_walker", run_id)
        if sealed is None or trace is None:
            for rung, _ in phase_map:
                rung_events[rung][0][(cid, "diagnosis")] = Event("MISSING")
            continue
        if (
            sealed["method"] != "combined"
            or sealed["diagnosis"] != row["diagnosis"]
            or row.get("input_sha256", sealed["case_sha256"]) != sealed["case_sha256"]
        ):
            raise ValueError("attempt and sealed diagnosis disagree")
        outputs = {
            "initial": trace["initial"],
            "before_reread": trace["before_reread"],
            "sealed": sealed["diagnosis"],
        }
        for rung, phase_name in phase_map:
            output = outputs[phase_name]
            key = digest([run_id, cid, "diagnosis", None, output])
            jobs[key] = dict(
                key=key,
                run_id=run_id,
                case_id=cid,
                stage="diagnosis",
                option_id=None,
                candidate=output,
                input_sha256=sealed["case_sha256"],
            )
            rung_events[rung][0][(cid, "diagnosis")] = Event("VALID", output, key, None)

    rung_values, rung_summaries = {}, {}
    for rung in ("certify_fixed", "reader_only", "reader_walker", "combined"):
        vals, summary = score_arm(families, rung_events[rung], ratings)
        rung_values[rung] = vals
        rung_summaries[rung] = {
            "profile": summary["profile"],
            "diagnosis_statuses": dict(summary["planned_stage_statuses"]["diagnosis"]),
            "metrics": {m: summary["metrics"][m] for m in PRE_SEAL_METRICS},
        }

    step_pairs = {}
    for label, left, right in (
        ("certify_fixed_to_reader", "certify_fixed", "reader_only"),
        ("reader_to_walker", "reader_only", "reader_walker"),
        ("walker_to_combined", "reader_walker", "combined"),
        ("certify_fixed_to_combined", "certify_fixed", "combined"),
    ):
        raw_paired = paired(
            rung_values[left], rung_values[right], groups, draws, seed
        )
        step_pairs[label] = {
            m: raw_paired[m] for m in PRE_SEAL_METRICS if m in raw_paired
        }

    return {
        "rungs": rung_summaries,
        "paired_steps": step_pairs,
        "note": "Pre-Seal diagnosis causal ladder (Stage 5 Selector/Repair applies only to sealed outputs).",
    }, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=tuple(PHASES), required=True)
    parser.add_argument(
        "--runs",
        type=Path,
        required=True,
        help="CLI output directory containing attempts and stage exports",
    )
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--approvals", type=Path)
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--rating-requests", type=Path)
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="for combined, also compute the 4-rung Pre-Seal causal ladder (certify_fixed -> reader_only -> reader_walker -> combined)",
    )
    parser.add_argument(
        "--certify-fixed-runs",
        type=Path,
        default=None,
        help="optional separate run directory containing certify_fixed attempts for --ladder (defaults to --runs)",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1011)
    args = parser.parse_args()
    raw = args.key.read_bytes()
    key = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    decisions = human_decisions(args.approvals, key, sha) if args.approvals else {}
    families, groups = approved_families(key, decisions, args.split)
    stages = {}
    for name in ("stage2_reader", "stage3_walker", "stage4_sealed"):
        path = args.runs / (name + ".jsonl")
        if path.is_file():
            records = read_jsonl(path)
            stages[name] = {r["key"]: r for r in records}
            if len(records) != len(stages[name]):
                raise ValueError("duplicate stage keys")
    rows = run_records(args.runs)
    ratings = load_ratings(read_jsonl(args.ratings)) if args.ratings else {}
    table, jobs = verification(
        families,
        rows,
        stages,
        args.method,
        ratings,
    )
    output = dict(key_sha256=sha, split=args.split, **table)
    if args.ladder:
        if args.method != "combined":
            parser.error("--ladder requires --method combined")
        cf_rows = (
            run_records(args.certify_fixed_runs)
            if args.certify_fixed_runs is not None
            else rows
        )
        ladder_report, ladder_jobs = causal_ladder(
            families,
            groups,
            rows,
            stages,
            ratings,
            certify_rows=cf_rows,
            draws=args.bootstrap,
            seed=args.seed,
        )
        jobs.update(ladder_jobs)
        output["causal_ladder"] = ladder_report
    output["grading_jobs"] = len(jobs)
    if args.rating_requests:
        args.rating_requests.write_text(
            "".join(canonical(jobs[k]) + "\n" for k in sorted(jobs)), encoding="utf-8"
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
