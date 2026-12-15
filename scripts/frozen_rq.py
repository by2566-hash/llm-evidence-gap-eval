"""Read frozen records. Produce reports only from complete Test ratings."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import fill_macros as paper
import post_review_helper as h
from src.verification import committed
from src.contracts import canonical, digest

ARMS = ROOT / "runs/frozen_test_v4pro/arms"
KEY = ROOT / "step2/preview_test/owner/key.json"
APPROVALS = ROOT / "private/test_review_20261208/approvals.json"
MAIN = ARMS / "main_with_gap"
WITHOUT = ARMS / "selector_without_gap"
ORACLE = ARMS / "oracle_recovery"
PRIMARY = {"gap_id_strict_incomplete": 12, "gap_id_strict": 24, "unsupported_all": 48}
DOWNSTREAM = {"selection_accuracy": 12, "supported_recovery_selector": 12}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify_sources(jobs):
    for arm, expected in [
        (MAIN, (300, 287, 10, 3)),
        (WITHOUT, (12, 12, 0, 0)),
        (ORACLE, (60, 57, 0, 3)),
        (ARMS / "probes_revoke_only", (12, 9, 3, 0)),
        (ARMS / "probes_allow_edit", (6, 3, 3, 0)),
    ]:
        rows = h.run_records(arm)
        valid = sum(z["attempt_status"] == "VALID" for z in rows)
        blocked = sum(z["stages"]["repair"]["status"] == "BLOCKED" for z in rows)
        require(
            (
                len({(z["case_id"], z["method"], z["repair_mode"]) for z in rows}),
                valid,
                len(rows) - valid - blocked,
                blocked,
            )
            == expected,
            "Track 2 statuses changed: " + arm.name,
        )
    raw = KEY.read_bytes()
    fam = json.loads(raw)
    decisions = h.human_decisions(APPROVALS, fam, hashlib.sha256(raw).hexdigest())
    families, groups = h.approved_families(fam, decisions, split="test")
    from src.evaluation import arm_events

    eligible = []
    for arm, mode in [(MAIN, "selector"), (WITHOUT, "selector"), (ORACLE, "oracle")]:
        events, _, _ = arm_events(h.run_records(arm), "combined", families, {})
        answered = {}
        for f in families:
            cid = f["case_ids"]["incomplete"]
            ev = events[cid, "repair_" + mode]
            if (
                ev.status == "VALID"
                and ev.option_id in f["effective_options"]
                and ev.value["decision"] == "ANSWER"
            ):
                answered[cid] = ev.rating_key
        eligible.append(answered)
    with_gap, without, oracle = eligible
    require(
        len(with_gap) == 9
        and with_gap == oracle
        and len(without) == 5
        and without.items() <= with_gap.items(),
        "Recovery opportunity keys differ",
    )
    sources = []
    for arm, methods in [
        (MAIN, h.METHODS),
        (WITHOUT, ["combined"]),
        (ORACLE, h.METHODS),
    ]:
        rows = h.run_records(arm)
        _, requests = h.report(families, groups, {m: (m, rows) for m in methods}, {})
        sources.append(requests)
    main = h.run_records(MAIN)
    stages = h._load_stages(MAIN)
    _, v = h.verification(families, main, stages, "combined", {})
    _, l = h.causal_ladder(families, groups, main, stages, {})
    require(
        [len(x) for x in sources] + [len(v.keys() | l.keys())] == [287, 24, 114, 101],
        "Source counts changed",
    )
    merged = {}
    for source in [*sources, v, l]:
        for k, r in source.items():
            require(merged.setdefault(k, r) == r, "Conflicting jobs")
    require(
        len(merged) == len(jobs) and merged == {r["key"]: r for r in jobs},
        "Frozen key mismatch",
    )


def withdrawals(ratings):
    stages = h._load_stages(MAIN)
    n = changed = strict = 0
    for r in h.run_records(MAIN):
        if (r["method"], r["repair_mode"], r["attempt_status"]) != (
            "combined",
            "none",
            "VALID",
        ):
            continue
        n += 1
        t = committed(stages, "stage3_walker", r["run_id"])
        final = r["diagnosis"]
        require(t["before_reread"] == final, "Unexpected reread change")
        if t["initial"]["decision"] == "ANSWER" and final["decision"] == "ABSTAIN":
            changed += 1
            g = ratings[digest([r["run_id"], r["case_id"], "diagnosis", None, final])]
            require(
                g["decision_correct"], "Unexpected withdrawal on sufficient evidence"
            )
            strict += int(
                g["gap_coverage"] == "complete" and g["extra_gap_requests"] is False
            )
    require((n, changed) == (47, 7), "Unexpected withdrawal count")
    return strict


def repair_breakdown(ratings):
    """Partition all 12 pairs without interpreting a wrong choice as an Answerer failure."""
    from src.evaluation import arm_events

    raw = KEY.read_bytes()
    fam = json.loads(raw)
    decisions = h.human_decisions(APPROVALS, fam, hashlib.sha256(raw).hexdigest())
    families, _ = h.approved_families(fam, decisions, split="test")
    groups = {}
    for arm, mode in [(WITHOUT, "selector"), (MAIN, "selector"), (ORACLE, "oracle")]:
        events, _, _ = arm_events(h.run_records(arm), "combined", families, {})
        results = {}
        for f in families:
            cid = f["case_ids"]["incomplete"]
            ev = events[cid, "repair_" + mode]
            if ev.option_id not in f["effective_options"]:
                label = "ineffective"
            elif ev.status != "VALID":
                label = "error"
            elif ev.value["decision"] == "ABSTAIN":
                label = "abstained"
            else:
                grade = ratings[ev.rating_key]
                correct, supported = grade["answer_correct"], grade["answer_supported"]
                require(
                    type(correct) is bool and type(supported) is bool,
                    "Unrated effective answer",
                )
                label = ("correct" if correct else "wrong") + (
                    "_supported" if supported else "_unsupported"
                )
            results[cid] = label
        require(len(results) == 12, "Incomplete recovery partition")
        groups[arm.name] = results
    return groups


def report(summary):
    main = summary["table1_main"]
    sel = summary["table2_selector_ablation"]
    oracle = summary["table2_oracle"]["arms"]
    ver = summary["table3_verification"]
    lines = [
        "# Frozen Test · Luna A",
        "",
        "Original Dev gate DEV_NO_GO. Owner exception for CAL-07 after observing results. "
        "Paired differences use 1,000 source-group bootstrap draws, seed 1011. "
        "Positive and negative flips count metric 0→1 and 1→0. Lower unsupported is better.",
        "",
        "## RQ1 · Diagnosis",
        "",
        "|Method|Strict /12|Strict /24|Unsupported /48|Answered /48|False abstention complete /12|",
        "|---|---|---|---|---|---|",
    ]

    def count(metrics, name, n):
        m = metrics[name]
        require(
            m["denominator"] == n and m["rate"] is not None and not m["pending"], name
        )
        return f"{m['numerator_confirmed']}/{n}"

    for method in h.METHODS:
        metrics = main["arms"][method]["metrics"]
        lines.append(
            "|"
            + "|".join(
                [method]
                + [
                    count(metrics, k, n)
                    for k, n in {
                        **PRIMARY,
                        "coverage": 48,
                        "unnecessary_abstention_complete": 12,
                    }.items()
                ]
            )
            + "|"
        )

    def pairs(table, names, left, right):
        lines.extend(
            [
                "",
                f"{right} minus {left}",
                "",
                "|Metric|Δ pp|95% CI (pp)|0→1|1→0|",
                "|---|---|---|---|---|",
            ]
        )
        for k, n in names.items():
            p = table["paired"][k]
            delta = p["right_minus_left"]
            get = lambda arm: table["arms"][arm]["metrics"][k]["numerator_confirmed"]
            diff = get(right) - get(left)
            require(
                p["planned_pairs"] == p["observed_pairs"] == n
                and p["clusters_observed"] == 12
                and p["right_only_1"] - p["left_only_1"] == diff
                and abs(delta - diff / n) < 1e-9,
                k,
            )
            a, b = p["group_bootstrap_95"]
            lines.append(
                f"|{k}|{delta * 100:+.1f}|[{100 * a:+.1f}, {100 * b:+.1f}]|{p['right_only_1']}|{p['left_only_1']}|"
            )

    pairs(main, PRIMARY, "certify_fixed", "combined")
    lines.extend(
        [
            "",
            "Diagnosis only, including cached calls. Logical tokens do not represent spend.",
            "",
            "|Method|Failures|Logical calls|Logical tokens|",
            "|---|---|---|---|",
        ]
    )
    rows = h.run_records(MAIN)
    for method in h.METHODS:
        base = [r for r in rows if r["method"] == method and r["repair_mode"] == "none"]
        calls = [c for r in base for c in r["calls"]]
        tokens = sum(c["usage"]["total_tokens"] for c in calls)
        errors = sum(r["attempt_status"] != "VALID" for r in base)
        lines.append(f"|{method}|{errors}/48|{len(calls)}|{tokens:,}|")
    require(ver["reread_executed"] == 22, "Re-read count mismatch")
    lines.extend(
        [
            "",
            "## RQ2 · Verification",
            "",
            f"{ver['strict_withdrawals']}/7 withdrawn answers identified the gap strictly. "
            "22 rereads changed zero final diagnoses. One execution failure leaves net gain over 48 unavailable.",
            "",
            "|Stage|Wrong → correct|Correct → wrong|Both wrong|Both correct|",
            "|---|---|---|---|---|",
        ]
    )
    for name, t in ver["transitions"].items():
        cells = [
            t[k]
            for k in (
                "wrong_to_correct",
                "correct_to_wrong",
                "wrong_to_wrong",
                "correct_to_correct",
            )
        ]
        require(
            sum(cells) == t["evaluated"] == 47
            and t["unresolved"] == {"failed_run": 1}
            and t["net_gain"] is None,
            name,
        )
        lines.append("|" + name + "|" + "|".join(map(str, cells)) + "|")
    lines.extend(
        [
            "",
            "## RQ3 · Selection and supported recovery",
            "",
            "|Condition|Selected|Recovered|",
            "|---|---|---|",
        ]
    )
    for arm in ("combined_without_gap", "combined_with_gap"):
        lines.append(
            "|"
            + arm
            + "|"
            + "|".join(
                count(sel["arms"][arm]["metrics"], k, n) for k, n in DOWNSTREAM.items()
            )
            + "|"
        )
    lines.append(
        "|Oracle|—|"
        + count(oracle["combined"]["metrics"], "supported_recovery_oracle", 12)
        + "|"
    )
    pairs(sel, DOWNSTREAM, "combined_without_gap", "combined_with_gap")
    lines.extend(
        [
            "",
            "Outcomes after evidence selection. All columns are mutually exclusive.",
            "",
            "|Arm|Ineffective|Abstained|Error|Wrong, supported|Wrong, unsupported|Correct, unsupported|Correct, supported|",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for arm, outcomes in summary["repair_breakdown"].items():
        counts = [
            list(outcomes.values()).count(k)
            for k in (
                "ineffective",
                "abstained",
                "error",
                "wrong_supported",
                "wrong_unsupported",
                "correct_unsupported",
                "correct_supported",
            )
        ]
        ref = (
            oracle["combined"]["metrics"]["supported_recovery_oracle"]
            if arm == ORACLE.name
            else sel["arms"][
                "combined_with_gap" if arm == MAIN.name else "combined_without_gap"
            ]["metrics"]["supported_recovery_selector"]
        )
        require(
            sum(counts) == 12 and counts[-1] == ref["numerator_confirmed"],
            "Recovery partition mismatch",
        )
        lines.append("|" + arm + "|" + "|".join(map(str, counts)) + "|")
    rec = sel["paired"]["supported_recovery_selector"]
    require(
        rec["left_only_1"] == 0
        and 0 <= rec["right_only_1"] <= 4
        and oracle["combined"]["metrics"]["supported_recovery_oracle"][
            "numerator_confirmed"
        ]
        == sel["arms"]["combined_with_gap"]["metrics"]["supported_recovery_selector"][
            "numerator_confirmed"
        ],
        "Recovery violates shared-key identity",
    )
    p = sel["paired"]["selection_accuracy"]
    require(
        (p["right_only_1"], p["left_only_1"], list(p["group_bootstrap_95"]))
        == (6, 1, [0, 0.75]),
        "Selection mismatch",
    )
    lines.extend(
        [
            "",
            "Nine pairs supplied a report. Three compared explicit null with omission. "
            "A gain above 20 pp is a post hoc practical target only. No open-retrieval claims.",
            "",
        ]
    )
    return "\n".join(lines)


def render(ratings, calibration):
    text = "".join(
        canonical(dict(key=k, rating=ratings[k])) + "\n" for k in sorted(ratings)
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "ratings.jsonl"
        path.write_text(text)
        summary, _ = h.summarize_results(
            key_path=KEY,
            approvals_path=APPROVALS,
            ratings_path=path,
            main_arm=MAIN,
            no_gap_arm=WITHOUT,
            oracle_arm=ORACLE,
            probes_key=ROOT / "step2/preview_probes/owner/key.json",
            probes_revoke_arm=ARMS / "probes_revoke_only",
            probes_edit_arm=ARMS / "probes_allow_edit",
        )
    summary["table3_verification"]["strict_withdrawals"] = withdrawals(ratings)
    summary["repair_breakdown"] = repair_breakdown(ratings)
    md = report(summary)
    values = paper.build_macro_values(summary, arms_root=ARMS, calibration=calibration)
    require(
        set(values) == paper.declared_tbd_macros(ROOT / "paper/macros.tex"),
        "Unexpected macro set",
    )
    missing = [k for k, v in values.items() if "\\TBD" in v]
    require(not missing, f"Unresolved macros: {missing}")
    return {
        "ratings.jsonl": text,
        "calibration.json": canonical(calibration),
        "summary.json": canonical(summary),
        "RQ1-RQ3.md": md,
        "results_values.tex": paper.render_tex(values),
    }
