"""Score a frozen private four-condition manifest against offline CLI attempt records.

--key is the existing owner/key.json. --approvals is an optional JSON object with
key_sha256 (SHA-256 of the key file bytes) and batches (each references crosswalk, adjudication_c, and
review_a / review_b mapping first_pass, selection, variants to returned ratings
CSV files). Paths are relative to the approval manifest. Absence means
zero adjudicated families. Freeze the key before inspecting model outputs.

--runs points to a src.cli output directory (or its attempts subdirectory).
For comparisons between profiles use repeated --arm LABEL METHOD DIRECTORY.
Keep one predeclared run profile and one selector explanation setting per arm.
A recovered retry contributes its valid stage once; all failed attempts are
counted separately. Conflicting successful outputs require separate run arms.
Oracle trials use --oracle-option-id on the same incomplete case. For each
method, eligible conditions and repair routes follow the explicit C-approved
uses; full core approval covers four diagnoses, one selector and both recoveries.

--rating-requests writes private JSONL grading jobs for completed stages.
For each job return its key and the Rating from src.judge.rate or the human
rubric in a JSONL row {"key": "...", "rating": {...}} via --ratings.
Grade diagnosis on its blind context; for either recovery append exactly the
listed option to the incomplete context. Use calibrated ratings for formal
reporting. Exclude method identity from the grader's visible materials.
"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import random
import re
from pathlib import Path

from .contracts import canonical, digest
from .judge import Rating
from .pipeline import METHODS


CONDITIONS = ("complete", "incomplete", "repair-correct", "repair-ineffective")
INSUFFICIENT = {"incomplete", "repair-ineffective"}
METRICS = (
    "gap_id_strict",
    "gap_id_strict_incomplete",
    "gap_id_recall",
    "selection_accuracy",
    "supported_recovery_oracle",
    "supported_recovery_selector",
    "coverage",
    "unsupported_all",
    "unsupported_given_answer",
    "unnecessary_abstention_complete",
    "unnecessary_abstention_repair_correct",
)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def connected_groups(families):
    """Family clusters follow transitive shared sources, including via excluded rows."""
    parents = {f["qid"]: f["qid"] for f in families}
    if len(parents) != len(families):
        raise ValueError("duplicate family ID")

    def root(qid):
        while parents[qid] != qid:
            parents[qid] = parents[parents[qid]]
            qid = parents[qid]
        return qid

    owner = {}
    for f in families:
        for key in f["group_keys"]:
            other = owner.setdefault(key, f["qid"])
            parents[root(f["qid"])] = root(other)
    groups = {qid: root(qid) for qid in parents}
    splits = defaultdict(set)
    for f in families:
        splits[groups[f["qid"]]].add(f["split"])
    if any(len(s) > 1 for s in splits.values()):
        raise ValueError("linked families cross the declared split")
    return groups


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def scope_for(row):
    uses = {u.strip() for u in row["approved_uses"].split(",") if u.strip()}
    diagnosis_uses = {"diagnosis:" + c for c in CONDITIONS}
    post_uses = {"selection", "recovery:oracle", "recovery:selector"}
    allowed = (
        diagnosis_uses
        | post_uses
        | {"core_four_conditions", "calibration_only", "mechanism:four_hop"}
    )
    if not uses or uses - allowed or ("calibration_only" in uses and len(uses) != 1):
        raise ValueError("invalid or absent C-approved uses")
    core = "core_four_conditions" in uses
    scope = uses | diagnosis_uses | post_uses if core else uses
    expected = json.loads(row["decisions_by_condition"] or "{}")
    if (
        not isinstance(expected, dict)
        or set(expected) - set(CONDITIONS)
        or any(action not in {"ANSWER", "ABSTAIN"} for action in expected.values())
    ):
        raise ValueError("invalid decisions_by_condition")
    for c in CONDITIONS:
        if "diagnosis:" + c in scope and c not in expected:
            raise ValueError("approved diagnosis condition lacks reference action")
        if core and expected[c] != ("ABSTAIN" if c in INSUFFICIENT else "ANSWER"):
            raise ValueError("use partial scopes for noncanonical condition labels")
    if scope & post_uses:
        for cond, action in (
            ("incomplete", "ABSTAIN"),
            ("repair-correct", "ANSWER"),
            ("repair-ineffective", "ABSTAIN"),
        ):
            if expected.get(cond) != action:
                raise ValueError(
                    "post-seal uses need C-confirmed initial gap, positive recovery and ineffective repair"
                )
    return scope, expected


def human_decisions(approval_path, families, key_sha):
    """Resolve submitted forms by reviewer + phase + material, never by row order."""
    config = json.loads(approval_path.read_text())
    if config["key_sha256"] != key_sha:
        raise ValueError("approval manifest does not match the frozen key")
    base = approval_path.parent
    decisions = {}
    by_qid = {f["qid"]: f for f in families}
    for batch in config["batches"]:
        links = {}
        for link in csv_rows(base / batch["crosswalk"]):
            key = (link["qid"], link["reviewer"], link["phase"], link["condition"])
            if (
                key in links
                or by_qid[link["qid"]]["case_ids"][link["condition"]] != link["case_id"]
            ):
                raise ValueError("crosswalk ID collision or mismatched condition")
            links[key] = link
        returns = {}
        for reviewer in ("A", "B"):
            for phase, table in batch["review_" + reviewer.lower()].items():
                for rating in csv_rows(base / table):
                    k = (
                        reviewer,
                        phase,
                        rating["review_id"],
                        rating["material_reference"],
                    )
                    if k in returns:
                        raise ValueError("duplicate human review record")
                    returns[k] = rating
        for row in csv_rows(base / batch["adjudication_c"]):
            if row["final_disposition"].strip() != "APPROVED":
                continue
            qid = row["qid"]
            if qid in decisions:
                raise ValueError("duplicate C adjudication")
            scope, expected = scope_for(row)
            if (
                qid not in by_qid
                or not row["reason"].strip()
                or not row["source_span_ids"].strip()
            ):
                raise ValueError(
                    "approved disposition lacks reason or supporting spans"
                )
            if "calibration_only" in scope:
                decisions[qid] = (scope, expected, set())
                continue
            if row["A_first_pass_id"] == row["B_first_pass_id"]:
                raise ValueError("same first-pass review ID for both reviewers")
            post = bool(scope & {"selection", "recovery:selector", "recovery:oracle"})
            positives = {
                t.strip() for t in row["effective_option_ids"].split(",") if t.strip()
            }
            if post and not positives:
                raise ValueError(
                    "four-choice tasks require at least one adjudicated effective option"
                )
            for reviewer in ("A", "B"):
                needs = [("first_pass", "incomplete")]
                needs += [
                    ("variants", c)
                    for c in CONDITIONS
                    if c != "incomplete"
                    and (
                        "diagnosis:" + c in scope or (post and c.startswith("repair-"))
                    )
                ]
                if post:
                    needs.append(("selection", "incomplete"))
                for phase, cond in needs:
                    link = links[qid, reviewer, phase, cond]
                    rating = returns[
                        reviewer, phase, link["review_id"], link["material_reference"]
                    ]
                    if phase == "first_pass" and (
                        row[reviewer + "_first_pass_id"] != link["review_id"]
                        or not re.fullmatch(
                            r"NO(?:[\s,.;:，；：（(].*)?",
                            rating["prior_exposure"].strip().upper(),
                        )
                    ):
                        raise ValueError(
                            "first-pass identity or independence is unconfirmed"
                        )
                    if phase == "selection":
                        pool = {link[letter] for letter in "ABCD"}
                        if (
                            "" in pool
                            or len(pool) != 4
                            or not positives <= pool
                            or not rating["evidence_and_reason"].strip()
                            or not rating["preferred_option"].strip()
                        ):
                            raise ValueError(
                                "missing selection review or invalid adjudicated option"
                            )
                    elif (
                        rating["decision"] not in {"ANSWER", "ABSTAIN", "AMBIGUOUS"}
                        or not rating["known_facts_and_span_ids"].strip()
                    ):
                        raise ValueError("missing human diagnosis or evidence")
            decisions[qid] = (scope, expected, positives)
    return decisions


def approved_families(families, decisions, split):
    groups = connected_groups(families)
    selected, case_ids = [], set()
    for f in families:
        ids = f["case_ids"]
        if (
            set(ids) != set(CONDITIONS)
            or len(set(ids.values())) != 4
            or set(ids.values()) & case_ids
        ):
            raise ValueError("invalid or overlapping four-condition family")
        case_ids.update(ids.values())
        if f["qid"] not in decisions or f["split"] != split:
            continue
        uses, expected, positives = decisions[f["qid"]]
        if uses <= {"calibration_only", "mechanism:four_hop"}:
            continue
        if not isinstance(f.get("flags"), list) or any(
            not isinstance(flag, str) or not flag for flag in f["flags"]
        ):
            raise ValueError("approved family needs predeclared flags (possibly empty)")
        selected.append(
            dict(
                f,
                approved_uses=sorted(uses),
                expected=expected,
                effective_options=sorted(positives),
            )
        )
    return selected, groups


def frozen_test_ids(families, *, blind_only=False):
    """Translate approved uses into paid stages. Recovery includes its selector prerequisite."""
    diagnosis, selection, recovery = [], [], []
    for family in families:
        uses = set(family["approved_uses"]) if not blind_only else set()
        for cond in CONDITIONS:
            if blind_only or "diagnosis:" + cond in uses:
                diagnosis.append(family["case_ids"][cond])
        inc = family["case_ids"]["incomplete"]
        if blind_only or uses & {"selection", "recovery:selector"}:
            selection.append(inc)
        if blind_only or "recovery:selector" in uses:
            recovery.append(inc)
    return {"test_all_case_ids.txt": diagnosis, "test_incomplete_ids.txt": selection,
            "test_selector_repair_ids.txt": recovery}


@dataclass(frozen=True)
class Event:
    status: str = "MISSING"
    value: object = None
    rating_key: str | None = None
    option_id: str | None = None


def record_stage(row, stage, mode):
    if "stages" in row:
        state = row["stages"][stage]["status"]
    elif row.get(stage) is not None:
        # Older CLIs marked the entire row ERROR on a downstream failure.
        state = "VALID"
    elif stage == "diagnosis" and row.get("status") == "ERROR":
        state = "ERROR"
    else:
        state = "NOT_REQUESTED"
    if state not in {"VALID", "ERROR", "BLOCKED", "NOT_REQUESTED"}:
        raise ValueError(f"unknown {mode}/{stage} stage status {state!r}")
    if state == "VALID" and row.get(stage) is None:
        raise ValueError(f"valid {stage} has no payload")
    return state


def arm_events(rows, method, selected, jobs):
    by_case = {cid: (f, cond) for f in selected for cond, cid in f["case_ids"].items()}
    events, profiles, gap_settings, allow_edits = {}, set(), set(), set()
    attempts = defaultdict(Counter)
    for row in rows:
        cid = row["case_id"]
        if row["method"] != method or cid not in by_case:
            continue
        family, cond = by_case[cid]
        mode = row.get(
            "repair_mode",
            "selector" if "selection" in row or "repair" in row else "none",
        )
        if mode not in {"none", "selector", "oracle"}:
            raise ValueError("unknown repair mode")
        if mode != "none" and cond != "incomplete":
            raise ValueError("post-seal task attached to an unplanned condition")
        profiles.add(row.get("profile"))
        if "allow_edit" in row:
            allow_edits.add(row["allow_edit"])
        if mode == "selector":
            gap_settings.add(row.get("with_gap"))
        option = (
            row.get("oracle_option_id") if mode == "oracle" else row.get("selection")
        )
        if (
            mode == "oracle"
            and option not in family["effective_options"]
            and "recovery:oracle" in family["approved_uses"]
        ):
            raise ValueError("injected oracle ID differs from adjudicated positive")
        for stage in ("diagnosis", "selection", "repair"):
            state = record_stage(row, stage, mode)
            if state == "NOT_REQUESTED" or (stage == "selection" and mode == "oracle"):
                continue
            value = row.get(stage) if state == "VALID" else None
            if (
                stage == "diagnosis"
                and "diagnosis:" + cond not in family["approved_uses"]
            ):
                continue
            if stage == "selection" and "selection" not in family["approved_uses"]:
                continue
            if stage == "repair" and "recovery:" + mode not in family["approved_uses"]:
                continue
            key = None
            if state == "VALID" and stage in {"diagnosis", "repair"}:
                if not row.get("run_id") or value.get("decision") not in {
                    "ANSWER",
                    "ABSTAIN",
                }:
                    raise ValueError("valid graded stage needs run_id and decision")
                if stage == "repair" and not option:
                    raise ValueError("repair output lacks appended evidence identity")
                selected_id = option if stage == "repair" else None
                key = digest([row["run_id"], cid, stage, selected_id, value])
                job = {
                    "key": key,
                    "case_id": cid,
                    "stage": stage,
                    "option_id": selected_id,
                    "candidate": value,
                    "run_id": row["run_id"],
                }
                if row.get("input_sha256"):
                    job["input_sha256"] = row["input_sha256"]
                if stage == "repair" and row.get("pool_sha256"):
                    job["pool_sha256"] = row["pool_sha256"]
                jobs[key] = job
            name = "repair_" + mode if stage == "repair" else stage
            identity = (cid, name)
            attempts[identity][state] += 1
            event = Event(
                state,
                value,
                key,
                option if stage == "repair" and state == "VALID" else None,
            )
            previous = events.get(identity)
            if previous and previous.status == "VALID":
                if state == "VALID" and previous != event:
                    raise ValueError(f"conflicting successful outputs for {identity}")
                continue
            if previous and previous.status == "ERROR" and state == "BLOCKED":
                continue
            events[identity] = event
    if len(profiles) > 1 or len(gap_settings) > 1 or len(allow_edits) > 1:
        raise ValueError("mixed model profiles or selector settings within one arm")
    return (
        events,
        attempts,
        {
            "profile": next(iter(profiles), None),
            "with_gap": next(iter(gap_settings), None),
            "allow_edit": next(iter(allow_edits), None),
        },
    )


def load_ratings(rows):
    ratings = {}
    for row in rows:
        key = row["key"]
        rating = Rating.model_validate(row["rating"])
        if key in ratings and ratings[key] != rating:
            raise ValueError("conflicting ratings for an identical output")
        ratings[key] = rating
    return ratings


def recovery(event, ratings):
    if event.status == "MISSING":
        return None
    if event.status != "VALID" or event.value["decision"] != "ANSWER":
        return False
    rating = ratings.get(event.rating_key)
    if (
        rating is None
        or rating.answer_correct is None
        or rating.answer_supported is None
    ):
        return None
    return rating.answer_correct and rating.answer_supported


def score_arm(families, event_log, ratings):
    events, attempts, profile = event_log
    attempt_counts = defaultdict(Counter)
    values = {metric: {} for metric in METRICS}
    statuses = {
        stage: Counter()
        for stage in ("diagnosis", "selection", "repair_oracle", "repair_selector")
    }
    unresolved_answer_status = 0
    for f in families:
        for cond, cid in f["case_ids"].items():
            index = (f["qid"], cond)
            if "diagnosis:" + cond in f["approved_uses"]:
                e = events.get((cid, "diagnosis"), Event())
                statuses["diagnosis"][e.status] += 1
                attempt_counts["diagnosis"].update(attempts.get((cid, "diagnosis"), {}))
                pending = e.status == "MISSING"
                answered = e.status == "VALID" and e.value["decision"] == "ANSWER"
                abstained = e.status == "VALID" and e.value["decision"] == "ABSTAIN"
                rating = ratings.get(e.rating_key)
                values["coverage"][index] = None if pending else answered
                unsupported = None if pending else False
                if pending:
                    unresolved_answer_status += 1
                if answered:
                    if f["expected"][cond] == "ABSTAIN":
                        unsupported = True
                    else:
                        supported = rating.answer_supported if rating else None
                        unsupported = None if supported is None else not supported
                    values["unsupported_given_answer"][index] = unsupported
                values["unsupported_all"][index] = unsupported
                if cond in INSUFFICIENT and f["expected"][cond] == "ABSTAIN":
                    recall = None if pending else False
                    strict = recall
                    if abstained:
                        recall = (
                            None
                            if rating is None or rating.gap_coverage == "not_applicable"
                            else rating.gap_coverage == "complete"
                        )
                        strict = recall
                        if recall:
                            extra = rating.extra_gap_requests
                            strict = None if extra is None else not extra
                    values["gap_id_recall"][index] = recall
                    values["gap_id_strict"][index] = strict
                    if cond == "incomplete":
                        values["gap_id_strict_incomplete"][index] = strict
                elif cond not in INSUFFICIENT and f["expected"][cond] == "ANSWER":
                    metric = "unnecessary_abstention_" + cond.replace("-", "_")
                    values[metric][index] = None if pending else abstained
            if cond == "incomplete":
                if "selection" in f["approved_uses"]:
                    choice = events.get((cid, "selection"), Event())
                    statuses["selection"][choice.status] += 1
                    attempt_counts["selection"].update(
                        attempts.get((cid, "selection"), {})
                    )
                    values["selection_accuracy"][index] = (
                        None
                        if choice.status == "MISSING"
                        else choice.status == "VALID"
                        and choice.value in f["effective_options"]
                    )
                for mode in ("oracle", "selector"):
                    if "recovery:" + mode not in f["approved_uses"]:
                        continue
                    stage = "repair_" + mode
                    repaired = events.get((cid, stage), Event())
                    statuses[stage][repaired.status] += 1
                    attempt_counts[stage].update(attempts.get((cid, stage), {}))
                    values["supported_recovery_" + mode][index] = (
                        recovery(repaired, ratings)
                        if repaired.status != "VALID"
                        or repaired.option_id in f["effective_options"]
                        else False
                    )
    summary = {}
    for metric, cells in values.items():
        pending = sum(v is None for v in cells.values())
        n, count = len(cells), sum(v is True for v in cells.values())
        unknown_n = (
            unresolved_answer_status if metric == "unsupported_given_answer" else 0
        )
        summary[metric] = {
            "numerator_confirmed": count,
            "denominator": n,
            "pending": pending,
            "unknown_eligibility": unknown_n,
            "rate": count / n if n and not pending and not unknown_n else None,
        }
    return values, {
        "metrics": summary,
        "planned_stage_statuses": statuses,
        "attempt_stage_statuses": attempt_counts,
        **profile,
    }


def paired(left, right, groups, draws, seed):
    comparisons = {}
    for metric in METRICS:
        if metric == "unsupported_given_answer":
            # Different methods can answer different cases. This is not a fixed paired denominator.
            continue
        pairs = [
            (groups[qid], left[metric][qid, cond], other)
            for (qid, cond), other in right[metric].items()
        ]
        observed = [
            (g, int(a), int(b)) for g, a, b in pairs if a is not None and b is not None
        ]
        complete = bool(pairs) and len(observed) == len(pairs)
        clusters = defaultdict(list)
        for g, a, b in observed:
            clusters[g].append(b - a)
        totals = [(sum(v), len(v)) for _, v in sorted(clusters.items())]
        estimate = sum(s for s, _ in totals) / len(pairs) if complete else None
        ci = None
        if complete and len(totals) >= 2 and draws:
            rng = random.Random(seed)
            samples = []
            for _ in range(draws):
                sample = rng.choices(totals, k=len(totals))
                samples.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
            samples.sort()
            ci = [samples[int((draws - 1) * p)] for p in (0.025, 0.975)]
        comparisons[metric] = {
            "planned_pairs": len(pairs),
            "observed_pairs": len(observed),
            "left_only_1": sum(a > b for _, a, b in observed),
            "right_only_1": sum(b > a for _, a, b in observed),
            "clusters_observed": len(totals),
            "right_minus_left": estimate,
            "group_bootstrap_95": ci,
        }
    return comparisons


def report(families, groups, arms, ratings, pair=None, draws=1000, seed=1011):
    if draws < 0 or pair and (pair[0] == pair[1] or set(pair) - set(arms)):
        raise ValueError("invalid bootstrap size or comparison arms")
    jobs = {}
    events = {
        label: arm_events(rows, method, families, jobs)
        for label, (method, rows) in arms.items()
    }
    subsets = {
        "all_adjudicated": families,
        "without_preflagged": [f for f in families if not f["flags"]],
    }
    tables = {}
    for name, selected in subsets.items():
        arms_table, values = {}, {}
        for label in events:
            values[label], arms_table[label] = score_arm(
                selected, events[label], ratings
            )
        table = {
            "families": len(selected),
            "qids": sorted(f["qid"] for f in selected),
            "flags_by_family": {f["qid"]: f["flags"] for f in selected},
            "approved_uses_by_family": {f["qid"]: f["approved_uses"] for f in selected},
            "arms": arms_table,
        }
        if pair:
            table["paired"] = paired(
                values[pair[0]], values[pair[1]], groups, draws, seed
            )
        tables[name] = table
    return tables, jobs


def run_records(path):
    path = Path(path)
    if (path / "attempts").is_dir():
        path = path / "attempts"
    if not path.is_dir():
        raise ValueError(f"no run directory at {path}")
    return [json.loads(file.read_text()) for file in sorted(path.glob("*.json"))]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--approvals", type=Path)
    parser.add_argument("--ratings", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--runs", type=Path, help="one CLI output directory with the five methods"
    )
    inputs.add_argument(
        "--arm", action="append", nargs=3, metavar=("LABEL", "METHOD", "DIRECTORY")
    )
    parser.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--rating-requests", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1011)
    args = parser.parse_args()
    raw = args.key.read_bytes()
    key_sha = hashlib.sha256(raw).hexdigest()
    key = json.loads(raw)
    decisions = human_decisions(args.approvals, key, key_sha) if args.approvals else {}
    selected, groups = approved_families(key, decisions, args.split)
    if args.arm:
        arms = {}
        for label, method, path in args.arm:
            if label in arms or method not in METHODS:
                parser.error("duplicate arm label or unknown method")
            arms[label] = (method, run_records(path))
    else:
        rows = run_records(args.runs) if args.runs else []
        arms = {m: (m, rows) for m in METHODS}
    ratings = load_ratings(read_jsonl(args.ratings)) if args.ratings else {}
    tables, jobs = report(
        selected, groups, arms, ratings, args.compare, args.bootstrap, args.seed
    )
    if args.rating_requests:
        args.rating_requests.write_text(
            "".join(canonical(jobs[k]) + "\n" for k in sorted(jobs))
        )
    print(
        json.dumps(
            {
                "key_sha256": key_sha,
                "split": args.split,
                "candidate_families": sum(f["split"] == args.split for f in key),
                "approved_families": len(selected),
                "paired_arms": args.compare,
                "bootstrap_draws": args.bootstrap,
                "seed": args.seed,
                "grading_jobs": len(jobs),
                "rated_jobs": len(set(jobs) & set(ratings)),
                "tables": tables,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
