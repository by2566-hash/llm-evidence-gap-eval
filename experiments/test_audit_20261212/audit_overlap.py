"""Read-only post hoc cross-tabulation of frozen Test families, calls and grades."""

import json
from collections import Counter, defaultdict
from pathlib import Path
import audit_verification as prior
from audit_luna_results import (
    A,
    MAIN,
    SELECT,
    ORACLE,
    ROOT,
    read,
    require,
    score,
    verify,
)

HERE = Path(__file__).resolve().parent
METHODS = ("direct", "structured", "identify_verify", "certify_fixed", "combined")


def audit():
    grades, _, sha, _ = verify()
    traj = prior.audit()
    require(
        json.loads(json.dumps(traj)) == read(HERE / "verification_posthoc.json")
        and sha == traj["archive_sha256"],
        "trajectory drift",
    )
    families = sorted(
        read(ROOT / "step2/preview_test/owner/key.json"), key=lambda f: f["qid"]
    )
    index = {
        f["case_ids"]["incomplete"]: (i, f["positive"])
        for i, f in enumerate(families, 1)
    }
    blocked = {}
    reference = {}
    counts, outputs, recovered = {}, {}, {}
    for arm, mode in ((MAIN, "selector"), (SELECT, "selector"), (ORACLE, "oracle")):
        methods = ("combined",) if arm == SELECT else METHODS
        table, successes = {}, {m: [] for m in methods}
        events = Counter()
        by_family = defaultdict(list)
        for p in sorted((A / arm / "attempts").glob("*.json")):
            r = read(p)
            if r["repair_mode"] != mode:
                continue
            m, cid = r["method"], r["case_id"]
            n, positive = index[cid]
            require(
                m in methods and (m, n) not in table, "unexpected/duplicate attempt"
            )
            opt = r.get("selection" if mode == "selector" else "oracle_option_id")
            status = r["stages"]["repair"]["status"]
            table[m, n] = status
            events["planned"] += 1
            events["status_" + status] += 1
            if status == "BLOCKED":
                require(
                    not any(c["stage"] == "answerer" for c in r["calls"]),
                    "blocked call",
                )
                continue
            if opt != positive:
                require(mode != "oracle", "wrong oracle evidence")
                continue
            calls = [c for c in r["calls"] if c["stage"] == "answerer"]
            require(len(calls) == 1 and status == "VALID", "unusable positive")
            call, d = calls[0], r["repair"]
            k = score.digest([r["run_id"], cid, "repair", opt, d])
            g = grades[k]
            ok = bool(
                d["decision"] == "ANSWER"
                and g["answer_correct"]
                and g["answer_supported"]
            )
            record = (call["key"], score.digest(d), g, ok)
            if arm == MAIN:
                reference.setdefault(n, record)
            require(
                record == reference[n],
                "different input, output or grade on effective option",
            )
            events["effective_calls"] += 1
            events["cache_hits"] += int(call["cached"])
            by_family[n].append((m, call["cached"]))
            if ok:
                successes[m].append(n)
        require(len(table) == len(methods) * 12, "incomplete arm")
        events["distinct_effective_keys"] = len({reference[n][0] for n in by_family})
        if arm == MAIN:
            require(
                len(reference) == 12
                and all(
                    sum(not cached for _, cached in v) == 1 for v in by_family.values()
                ),
                "expected one uncached call per family",
            )
        else:
            require(
                events["effective_calls"] == events["cache_hits"],
                "unexpected generation",
            )
        blocked[arm] = sorted(
            [m, i] for (m, i), status in table.items() if status == "BLOCKED"
        )
        counts[arm] = events
        recovered[arm] = {m: sorted(v) for m, v in successes.items()}
        outputs[arm] = {
            n: sorted(m for m, _ in v) for n, v in sorted(by_family.items())
        }
    union = sorted(set().union(*recovered[MAIN].values()))
    require(
        len(union) == 5
        and all(recovered[MAIN][m] == union for m in METHODS[1:])
        and len(recovered[MAIN]["direct"]) == 4,
        "family overlap",
    )
    require(
        ["direct", 3] in blocked[MAIN] and 3 not in recovered[MAIN]["direct"],
        "Direct missing family",
    )
    flow = defaultdict(list)
    for i, v in reference.items():
        a = "combined" in outputs[SELECT].get(i, [])
        b = "combined" in outputs[MAIN].get(i, [])
        if a != b:
            outcome = (
                "supported"
                if v[3]
                else ("unsupported" if v[2]["decision_correct"] else "abstained")
            )
            flow[("gained_" if b else "lost_") + outcome].append(i)
    flow = {k: sorted(v) for k, v in sorted(flow.items())}
    require(
        flow
        == {
            "gained_supported": [3, 6, 7],
            "gained_unsupported": [1],
            "gained_abstained": [5, 9],
            "lost_abstained": [12],
        },
        "selection-to-recovery flow",
    )
    conditions, gains = {}, []
    for condition in ("incomplete", "repair-ineffective"):
        rows = [
            r
            for r in traj["trajectory_rows"]
            if r["condition"] == condition and r["status"] == "valid"
        ]
        errors = [r for r in rows if r["decision_change"].startswith("ANSWER")]
        withdrawals = [r for r in errors if r["decision_change"] == "ANSWER -> ABSTAIN"]
        fixes = [r for r in rows if r["reader"] != "pass" and r["walker"] == "pass"]
        require(
            all(r in fixes for r in withdrawals), "withdrawal did not strictly succeed"
        )
        conditions[condition] = dict(
            valid=len(rows),
            initial_answers=len(errors),
            withdrawn=len(withdrawals),
            fixes=len(fixes),
            report_only=len(fixes) - len(withdrawals),
        )
        if condition == "incomplete":
            for r in rows:
                i = r["family"]
                delta = int(i in recovered[MAIN]["combined"]) - int(
                    i in recovered[SELECT]["combined"]
                )
                require(r["recovery_delta"] == delta and delta >= 0, "recovery change")
                if delta:
                    require(
                        r["reader"] == r["walker"] == "pass" and not r["changed"],
                        "report changed",
                    )
                    gains.append(i)
    require(
        len(gains) == 3 and recovered[ORACLE]["combined"] == union,
        "combined comparison",
    )
    return dict(
        scope="Post hoc. Family indices sorted by qid. Counts refer to logical positions.",
        archive_sha256=sha,
        counts=counts,
        blocked=blocked,
        changed_selection_by_effective_response=flow,
        recovered=recovered,
        main_union=union,
        shared_effective_outputs={
            n: dict(call_key=v[0], output_sha256=v[1])
            for n, v in sorted(reference.items())
        },
        effective_methods=outputs,
        verification=conditions,
        additional_recoveries_on_unchanged_strict_reports=gains,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
