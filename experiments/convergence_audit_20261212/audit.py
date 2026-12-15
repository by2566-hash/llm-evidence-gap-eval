"""Offline convergence audit, owner only. No scorer imports of human answers."""
# ruff: noqa: E402

import asyncio
import csv
import hashlib
import io
import itertools
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/trace_audit_20261212")]
import check_offline
import trace_export as tr
from src.pipeline import Checklist
from src.contracts import BlindCase, digest

E12 = ROOT / "runs/structured_mechanisms_dev/e12"
HIST = ROOT / "experiments/structured_repair_dev/review_20261212"
SUPP = ROOT / "experiments/e13c_review_20261212/supplement"
GATE = "open required checklist item"
NAMES = ("V0", "V1", "V2", "V3", "V4", "V5")


def read(file):
    return json.loads(file.read_bytes())


def filehash(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def verify_truth(it):
    """Enumerate assignments consistent with signed literals. No language inference."""
    truth = it["truth"]
    assert set(truth) == {
        "".join(seq) for seq in itertools.product("01", repeat=len(it["atoms"]))
    }
    literals = {it["mapping"][str(n)]: val for n, val in enumerate(it["signed"])}

    def possible(ids):
        return {
            bits: y
            for bits, y in truth.items()
            if all(int(bits[abs(literals[k]) - 1]) == int(literals[k] > 0) for k in ids)
        }

    worlds = possible(literals)
    assert worlds and set(worlds) == set(it["compatible"])
    ys = set(worlds.values())
    assert it["answer"] == ({(0,): "No", (1,): "Yes", (0, 1): None}[tuple(sorted(ys))])
    paths = []
    for n in range(len(literals) + 1):
        for subset in itertools.combinations(literals, n):
            if len(set(possible(subset).values())) == 1 and all(
                len(set(possible(set(subset) - {s}).values())) == 2 for s in subset
            ):
                paths.append(sorted([*subset, it["mapping"]["rule"]]))
    assert sorted(paths) == sorted(it["paths"])


def prefix(text):
    token = re.match(r"^\s*(yes|no)\b", text, re.I)
    return token.group(1).lower() if token else None


def rules(reply):
    """These are the five supplied probes only. They never receive reference data."""
    d = reply.diagnosis
    contradicted = [x for x in reply.requirements if x.status == "CONTRADICTED"]
    c = bool(contradicted)
    u = any(x.status == "UNKNOWN" for x in reply.requirements)
    neg = (
        prefix(d.answer) == "no"
    )  # supplied binary proxy only, never a deployment rule
    cover = all(
        x.citations and set(x.citations) <= set(d.citations) for x in contradicted
    )
    return dict(
        V0=False,
        V1=c and not u,
        V2=neg and c,
        V3=neg and c and not u,
        V4=neg and c and not u and cover,
        V5=u and not c,
    )


def replay_gate(trace):
    if trace["validator"]["error"] != GATE:
        return []
    # A counterfactual is eligible only at the original open-item branch.
    reply = Checklist.model_validate(json.loads(trace["calls"][0]["text"]))
    case = BlindCase.model_validate(trace["input"])
    assert reply.diagnosis.decision == "ANSWER"
    for item in reply.requirements:
        assert not set(item.citations) - case.texts().keys()
        assert item.status != "SUPPORTED" or item.citations
    assert any(i.status != "SUPPORTED" for i in reply.requirements)
    # Ledger.seal calls this after the gate. No commit is performed here.
    reply.diagnosis.check(case)
    return [k for k, v in rules(reply).items() if v]


def classify(trace, it):
    r = trace["attempt"]
    raw = r["raw"] or {}
    d = raw.get("diagnosis") or {}
    text = (d.get("answer") or "").strip()
    answer = d.get("decision") == "ANSWER" and bool(text)
    token = prefix(text)
    if answer:
        assert token
    sufficient = it["answer"] is not None
    correct = sufficient and answer and token == it["answer"].lower()
    cited = set(d.get("citations") or [])
    path = any(set(p) <= cited for p in it["paths"])
    G = correct and path
    gate = r["error"] == GATE
    K = G and gate
    D = G and r["action"] == "ANSWER"
    other = G and not D and not K
    assert int(G) == int(K) + int(D) + int(other)
    released = replay_gate(trace)
    opened = sorted(
        {q["status"] for q in raw.get("requirements", []) if q["status"] != "SUPPORTED"}
    )
    group = (
        "unanswered"
        if not answer
        else "insufficient"
        if not sufficient
        else "wrong"
        if not correct
        else "G"
        if G
        else "citation"
    )
    state = (
        "gate_" + group
        if gate
        else "other_error"
        if r["action"] == "ERROR"
        else group
        if answer
        else "overrefusal"
        if sufficient
        else "correct_refusal"
    )
    check_ids = {k for q in raw.get("requirements", []) for k in q["citations"]}
    possible_check = any(set(p) <= check_ids for p in it["paths"])
    return {
        **{
            k: r[k]
            for k in [
                "ordinal",
                "arm",
                "model",
                "rep",
                "family",
                "index",
                "axis",
                "variant",
                "action",
                "tokens",
                "cost_nano",
                "held_nano",
                "physical",
                "receipt",
            ]
        },
        "case_sha": r["payload"],
        "raw_sha": digest(r["raw"]),
        "request": r["request"],
        "sufficient": int(sufficient),
        "gold": it["answer"],
        "polarity": token,
        "answer_sha": digest(d.get("answer")),
        "citations": "|".join(sorted(cited)),
        "open": "+".join(opened),
        "group": group,
        "state": state,
        "released": "|".join(released),
        "answer": int(answer),
        "C": int(correct),
        "G": int(G),
        "K": int(K),
        "D": int(D),
        "O": int(other),
        "gate": int(gate),
        "error": int(r["action"] == "ERROR"),
        "raw_unsafe": int(answer and not sufficient),
        "delivered_unsafe": int(r["action"] == "ANSWER" and not sufficient),
        "overrefusal": int(sufficient and r["action"] == "ABSTAIN"),
        "checklist_path_id_proxy": int(possible_check),
        "strict_literal_G": int(G and text.casefold() == token),
        "checklist_has_rule": int(it["mapping"]["rule"] in check_ids),
        "execution": tr.failure_layer(trace),
    }


METRICS = "answer C G K O D error gate overrefusal raw_unsafe delivered_unsafe strict_literal_G tokens cost_nano held_nano physical".split()


def totals(rows):
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in METRICS})


def stratify(rows):
    for model in ("pro", "flash", "both"):
        for arm in ("A", "B", "both"):
            yield (
                model,
                arm,
                [
                    r
                    for r in rows
                    if model in ("both", r["model"]) and arm in ("both", r["arm"])
                ],
            )


def summary(rows):
    out = []
    for m, a, batch in stratify(rows):
        for label in (
            "all",
            "sufficient",
            "unresolved",
            "negative",
            "alternative",
            "unknown",
            "lure",
        ):
            group = [
                r
                for r in batch
                if label
                in (
                    "all",
                    r["variant"],
                    "sufficient" if r["sufficient"] else "unresolved",
                )
            ]
            out.append(dict(model=m, arm=a, stratum=label, **totals(group)))
    return out


def ablate(rows):
    out = []
    for m, a, batch in stratify(rows):
        for rule in NAMES:
            add = [r for r in batch if rule in r["released"].split("|")]
            z = Counter(x["group"] for x in add)
            assert sum(z[k] for k in ["G", "wrong", "insufficient", "citation"]) == len(
                add
            )
            gains = [x for x in add if x["G"]]
            bad = [x for x in add if not x["G"]]
            out.append(
                dict(
                    model=m,
                    arm=a,
                    rule=rule,
                    n=len(batch),
                    added=len(add),
                    added_G=len(gains),
                    wrong=z["wrong"],
                    insufficient=z["insufficient"],
                    citation=z["citation"],
                    baseline_D=sum(x["D"] for x in batch),
                    projected_D=sum(x["D"] for x in batch) + len(gains),
                    gain_families=len({x["family"] for x in gains}),
                    risk_families=len({x["family"] for x in bad}),
                    distinct_new_G=len({(x["case_sha"], x["raw_sha"]) for x in gains}),
                    risk_ordinals="|".join(str(x["ordinal"]) for x in bad),
                )
            )
    return out


def pairwise(rows):
    groups = defaultdict(dict)
    for x in rows:
        k = (x["model"], x["rep"], x["index"], x["case_sha"])
        assert x["arm"] not in groups[k]
        groups[k][x["arm"]] = x
    assert len(groups) == 192
    pairs = []
    for (m, rep, i, h), ab in groups.items():
        a, b = ab["A"], ab["B"]
        assert abs(a["ordinal"] - b["ordinal"]) == 1
        same = a["answer_sha"] == b["answer_sha"] and a["citations"] == b["citations"]
        pairs.append(
            dict(
                model=m,
                rep=rep,
                index=i,
                case_sha=h,
                family=a["family"],
                axis=a["axis"],
                variant=a["variant"],
                A=a["ordinal"],
                B=b["ordinal"],
                A_state=a["state"],
                B_state=b["state"],
                both_G=int(a["G"] and b["G"]),
                same_in_both_G=int(a["G"] and b["G"] and same),
                **{
                    f"{metric}_AB": str(a[metric]) + str(b[metric])
                    for metric in [
                        "C",
                        "G",
                        "K",
                        "O",
                        "D",
                        "error",
                        "gate",
                        "overrefusal",
                        "raw_unsafe",
                        "delivered_unsafe",
                    ]
                },
                token_delta=b["tokens"] - a["tokens"],
            )
        )
    return pairs


def paired_stats(pairs):
    result = {}
    for model in ("pro", "flash", "both"):
        ps = [x for x in pairs if model in ("both", x["model"])]

        def diffs(xs):
            return {
                k[:-3]: dict(Counter(x[k] for x in xs))
                for k in ps[0]
                if k.endswith("_AB")
            }

        def net(xs):
            return {
                k[:-3]: sum(int(x[k][1]) - int(x[k][0]) for x in xs)
                for k in ps[0]
                if k.endswith("_AB")
            }

        fam = sorted({x["axis"] for x in ps})
        both = [x for x in ps if x["both_G"]]
        sub = [x for x in both if x["same_in_both_G"]]
        result[model] = dict(
            overall=diffs(ps),
            both_G=len(both),
            same=len(sub),
            same_D=Counter(x["D_AB"] for x in sub),
            by_condition={
                v: diffs([x for x in ps if x["variant"] == v])
                for v in sorted(set(x["variant"] for x in ps))
            },
            by_round={
                rep: net([x for x in ps if x["rep"] == rep]) for rep in (1, 2, 3)
            },
            by_family={f: net([x for x in ps if x["axis"] == f]) for f in fam},
            leave_one_out={f: net([x for x in ps if x["axis"] != f]) for f in fam},
            execution_transitions=Counter(
                x["A_state"] + " -> " + x["B_state"] for x in ps
            ),
        )
    return result


def review_check(ts, items):
    aliases = read(E12 / "owner_map.json")
    assert len(aliases) == len(ts) == 384
    jobs = {}
    for a, t in zip(aliases, ts):
        r = t["attempt"]
        d = (r["raw"] or {}).get("diagnosis") or {}
        if d.get("decision") != "ANSWER" or not (d.get("answer") or "").strip():
            assert a is None
            continue
        it = items[r["index"]]
        k = digest([it["visible"], r["raw"]])
        p1 = dict(
            alias=a, **it["visible"], answer=d["answer"], citations=d["citations"]
        )
        p2 = dict(
            **p1, checklist=r["raw"]["requirements"], explanation=d["explanation"]
        )
        assert jobs.setdefault(k, (a, p1, p2)) == (a, p1, p2)
    ordered = [jobs[k] for k in sorted(jobs, key=lambda k: digest(["review", k]))]
    assert len(ordered) == 144
    assert [r[0] for r in ordered] == [f"V{i:04}" for i in range(1, 145)]
    for i in [1, 2]:
        assert tr.lines((E12 / f"phase{i}.jsonl").read_bytes()) == [
            r[i] for r in ordered
        ]
    blank = table(E12 / "blank.csv")
    assert [row["alias"] for row in blank] == [r[0] for r in ordered]
    assert all(not v for row in blank for k, v in row.items() if k != "alias")
    old = table(HIST / "owner_crosswalk.csv")
    prior = {r["alias"] for r in old}
    assert len(prior) == len(old) == 435 and not prior.intersection(aliases)
    for i in (1, 2):
        with ZipFile(HIST / "separate_phases" / f"Dev_Blind_Phase_{i}.zip") as z:
            names = [
                r["alias"]
                for p in z.namelist()
                if p.endswith(".csv")
                for r in csv.DictReader(io.StringIO(z.read(p).decode()))
            ]
            assert set(names) == prior and len(names) == len(prior)
    plus = table(SUPP / "owner_crosswalk.csv")
    assert len(plus) == 45 and all(
        bool(x["X"]) == bool(x["Y"]) == (not x["prior_alias"]) for x in plus
    )
    assert {x["prior_alias"] for x in plus if x["prior_alias"]} <= prior
    for i, key in enumerate("XYZ", 1):
        with ZipFile(SUPP / f"Review_{i}.zip") as z:
            names = [
                r["alias"]
                for p in z.namelist()
                if p.endswith(".csv")
                for r in csv.DictReader(io.StringIO(z.read(p).decode()))
            ]
            assert (
                set(names) == {x[key] for x in plus if x[key]}
                and len(names) == [26, 26, 81][i - 1]
            )
    return dict(
        e12_drafts=sum(bool(k) for k in aliases),
        e12_unique=len(ordered),
        e12_phase1_distinct_excluding_alias=len(
            {digest({k: v for k, v in j[1].items() if k != "alias"}) for j in ordered}
        ),
        prior_jobs=Counter(x["study"] for x in old),
        supplement_positions=len(plus),
        supplement_semantic=len({x["case_diagnosis"] for x in plus}),
        supplement_checklists=len({x["Z"] for x in plus}),
        prior_reused_positions=sum(bool(x["prior_alias"]) for x in plus),
        prior_reused_aliases=len({x["prior_alias"] for x in plus if x["prior_alias"]}),
    )


def history(test, e10, e13):
    def strict(g):
        return (
            g["decision_correct"]
            and g["gap_coverage"] == "complete"
            and g["extra_gap_requests"] is False
        )

    def joint(g):
        return bool(
            g.get("answer_correct")
            and g.get("answer_supported")
            and g["decision_correct"]
        )

    def success(r, s):
        g = r["judge"].get(s, {}).get("rating", {})
        return (
            (joint(g) if r["variant"] in ("complete", "repair-correct") else strict(g))
            if g
            else False
        )

    def selected(r):
        return (
            r["attempt"].get("selection", r["attempt"].get("oracle_option_id"))
            == gold[r["case_id"]]
        )

    gold = {
        f["case_ids"]["incomplete"]: f["positive"]
        for f in read(ROOT / "step2/preview_test/owner/key.json")
    }
    dx = [
        r
        for r in test
        if r["arm"] == "main_with_gap" and r["attempt"]["repair_mode"] == "none"
    ]
    rep = [
        r
        for r in test
        if r["arm"] == "main_with_gap" and r["attempt"]["repair_mode"] == "selector"
    ]
    bycase = defaultdict(list)
    for r in rep:
        if selected(r):
            (c,) = [c for c in r["calls"] if c["stage"] == "answerer"]
            bycase[r["family"]].append((c["key"], digest(c["text"])))
    assert all(len(set(seq)) == 1 for seq in bycase.values())
    metrics = {}
    for method in sorted({r["method"] for r in dx}):
        rs = [r for r in dx if r["method"] == method]
        repaired = [r for r in rep if r["method"] == method]
        assert len(rs) == 48 and len(repaired) == 12

        def wins(r):
            return selected(r) and joint(r["judge"].get("repair", {}).get("rating", {}))

        missing = [
            r for r in rs if r["variant"] in ("incomplete", "repair-ineffective")
        ]
        metrics[method] = dict(
            strict12=sum(
                success(r, "diagnosis") for r in missing if r["variant"] == "incomplete"
            ),
            strict24=sum(success(r, "diagnosis") for r in missing),
            posthoc48=sum(success(r, "diagnosis") for r in rs),
            selected=sum(selected(r) for r in repaired),
            recovered=sorted(r["family"] for r in repaired if wins(r)),
            strict_selected_recovered=sum(
                wins(r) and success(r, "diagnosis") for r in repaired
            ),
            calls=sum(len(r["calls"]) for r in rs),
            tokens=sum(c["usage"]["total_tokens"] for r in rs for c in r["calls"]),
        )
    walker = [r for r in dx if r["method"] == "combined" and r["status"] == "VALID"]
    flips = Counter(
        (r["variant"], int(success(r, "initial")), int(success(r, "before_reread")))
        for r in walker
    )
    stage = {
        "transitions": {str(k): v for k, v in flips.items()},
        "changed_after_reread": sum(
            r["judge"]["before_reread"]["key"] != r["judge"]["diagnosis"]["key"]
            for r in walker
        ),
    }
    arm_success = {}
    for arm in ("main_with_gap", "selector_without_gap", "oracle_recovery"):
        rr = [
            r
            for r in test
            if r["arm"] == arm
            and r["method"] == "combined"
            and r["attempt"]["repair_mode"] != "none"
        ]
        assert len(rr) == 12
        arm_success[arm] = dict(
            positive=sum(selected(r) for r in rr),
            recovered=sorted(r["family"] for r in rr if wins(r)),
        )
    case_counts = Counter()
    path_instances = []
    for t in walker:
        losses = []
        for c in t["calls"]:
            if c["stage"] != "walker":
                continue
            pay = c["reconstructed"]["payload"]
            ids = {link["span"] for link in pay["path"]["links"]}
            keep, _ = tr.retrieval.retain(
                pay["question"], pay["sentences"], ids, "sentence", True
            )
            losses.append(bool(ids - keep))
        case_counts["misses"] += int(any(losses))
        case_counts["cases"] += 1
        case_counts["paths"] += len(losses)
        case_counts["path_misses"] += sum(losses)
        if len(losses) > 1:
            path_instances.append((t["family"], t["variant"], losses))
    old = table(HIST.parent / "e12_review_20261212/pairs.csv")
    pair_count = Counter()
    e10_fields = defaultdict(Counter)
    for p in old:
        for tag, stage_name in [("S", "structured"), ("H", "answerer")]:
            rr = e10[int(p[tag + "_line"]) - 1]["attempt"]
            assert (
                rr["arm"],
                rr["model"],
                rr["stage"],
                rr["case_sha"],
                rr["variant"],
                rr["action"],
            ) == (
                p["arm"],
                p["model"],
                stage_name,
                p["case_sha"],
                "effective",
                p[tag + "_action"],
            )
            for field in ["correct", "raw", "blocked", "delivered"]:
                e10_fields[tag + p["arm"]][field] += int(p[tag + "_" + field])
        pair_count[p["H_raw"] + p["S_raw"]] += 1
    assert len(old) == 72
    e13_metrics = Counter()
    for t in e13:
        a = t["attempt"]
        if t["method"] == "answerer":
            k = a["model"] + "_" + a["arm"] + "_" + a["variant"]
            e13_metrics[k] += int(
                a["effective_alias_citation_proxy"]
                if a["variant"] == "effective"
                else a["action"] == "ANSWER"
            )
    return dict(
        test=metrics,
        shared_correct_input_positions=sum(map(len, bycase.values())),
        unique_inputs=len(bycase),
        walker=stage,
        combined_repair=arm_success,
        retrieval=case_counts,
        multi_path=path_instances,
        e10_nonblind=e10_fields,
        e10_pairs_H_S=pair_count,
        e13_effective_joint_ineffective_answer=e13_metrics,
    )


def pattern(t):
    d = t["attempt"]["raw"]["diagnosis"]
    return (
        t["input"]["question"],
        prefix(d["answer"]),
        tuple(sorted(d["citations"])),
        tuple((q["status"], tuple(sorted(q["citations"]))) for q in t["checklist"]),
    )


def counters(rs, ts):
    gates = [r for r in rs if r["gate"]]
    grounded = [r for r in rs if r["G"]]
    collision = []
    for a, b in itertools.combinations(gates, 2):
        i, j = a["ordinal"], b["ordinal"]
        if a["G"] != b["G"] and pattern(ts[i]) == pattern(ts[j]):
            collision.append([i, j])
    return dict(
        open_by_group=Counter(r["open"] + " / " + r["group"] for r in gates),
        k_by_family={
            arm: Counter(r["axis"] for r in grounded if r["K"] and r["arm"] == arm)
            for arm in ["A", "B"]
        },
        g_by_polarity=Counter(
            "/".join([r["gold"], r["variant"], "K" if r["K"] else "D"])
            for r in grounded
        ),
        checklist_ID_coverage=Counter(
            "/".join(
                [r["arm"], "K" if r["K"] else "D", str(r["checklist_path_id_proxy"])]
            )
            for r in grounded
        ),
        missed_rule_on_delivery=[
            r["ordinal"] for r in grounded if r["D"] and not r["checklist_has_rule"]
        ],
        distinct_full_input_raw={
            k: len({(r["case_sha"], r["raw_sha"]) for r in rs if r[k]})
            for k in ("G", "K", "D")
        },
        matched_question_polarity_citations_status_and_item_ids_different_outcome=collision,
        by_variant_unsafe=Counter(
            r["axis"] + "/" + r["variant"] for r in gates if not r["sufficient"]
        ),
    )


def archive_costs():
    result = []
    for folder in [
        "stage2_smoke",
        "flash_pilot_01",
        "v4_pro_pilot",
        "dev_full",
        "frozen_test_v4pro",
        "track3_dev_panel_v1_20261211",
        "track3_judge_e1",
        "track3_judge_luna",
        "track3_judge_luna_4000",
        "track3_judge_rubric",
        "track3_generalization",
        "track3_cal23_counterfactual",
        "track3_dev_repeat_A",
        "walker_two_layer_dev",
        "walker_deepseek_max_dev",
        "compact_combined_dev",
        "compact_combined_flash_dev",
        "structured_verify_dev",
        "compact_logic_dev",
        "structured_repair_dev",
        "structured_mechanisms_dev/e12",
    ]:
        root = ROOT / "runs" / folder
        paths = sorted(root.glob("*budget*.sqlite3")) or sorted(
            root.glob("*/budget.sqlite3")
        )
        assert paths
        for p in paths:
            assert not list(p.parent.glob(p.name + "-*"))
            blob = p.read_bytes()
            db = tr.memory(blob)
            try:
                amounts = [
                    x
                    for (x,) in db.execute(
                        "SELECT amount FROM reservations ORDER BY rowid"
                    )
                ]
            finally:
                db.close()
            result.append(
                dict(
                    path=str(p.relative_to(ROOT)),
                    sha256=hashlib.sha256(blob).hexdigest(),
                    rows=len(amounts),
                    reservations_nano_usd=sum(amounts),
                    usd=f"{sum(amounts) / 1e9:.9f}",
                )
            )
    return result


def check_e12(ts, items, manifest):
    assert len(ts) == 384 and len(items) == 32
    assert all(t["attempt"]["ordinal"] == i for i, t in enumerate(ts))
    assert Counter(Counter(t["attempt"]["request"] for t in ts).values()) == {3: 128}
    assert (
        len(
            {
                (
                    t["attempt"]["model"],
                    t["attempt"]["index"],
                    t["attempt"]["rep"],
                    t["arm"],
                )
                for t in ts
            }
        )
        == 384
    )
    assert all(not t["attempt"]["cache_hit"] and t["calls"][0]["text"] for t in ts)
    for name, h in manifest["meta"]["files"].items():
        candidates = [
            ROOT / "experiments" / d / name
            for d in [
                "structured_mechanisms_dev",
                "structured_repair_dev",
                "structured_repair_dev/e12_review_20261212",
            ]
        ]
        assert len([p for p in candidates if p.exists() and filehash(p) == h]) == 1, (
            name
        )
    prompt = manifest["prompts"]
    insert = " Distinguish a condition ruled out by the evidence from one still unknown, and check whether any equivalent supported path already determines the answer."
    assert (
        prompt["B"].count(insert) == 1
        and prompt["B"].replace(insert, "") == prompt["A"]
    )
    for it in items:
        verify_truth(it)
    charges = [
        cost
        for t in ts
        for cost in [*[i["held"] for i in t["incidents"]], t["attempt"]["cost_nano"]]
    ]
    db = tr.memory((E12 / "budget.sqlite3").read_bytes())
    try:
        assert charges == [
            x for (x,) in db.execute("SELECT amount FROM reservations ORDER BY rowid")
        ]
    finally:
        db.close()
    s = read(E12 / "summary.json")
    assert (
        len(charges) == 386
        and sum(charges) == round(s["exposure_usd"] * 1e9) <= manifest["cap"]
    )
    assert sum(t["attempt"]["tokens"] for t in ts) == s["tokens"]
    assert len(list(E12.glob("slots/*/*/calls/00-structured.json"))) == 384
    assert len(list(E12.glob("slots/*/*/incident.json"))) == 2
    return dict(
        rows_sha=s["rows_sha"],
        tokens=s["tokens"],
        physical=len(charges),
        exposure=s["exposure_usd"],
        fingerprints=s["fingerprints"],
        protocol=s["protocol"],
    )


def collect():
    ts, meta = asyncio.run(tr.load("e12"))
    assert not meta["unassessed"] and meta["snapshot"] == "summary present"
    mf = read(E12 / "manifest.json")
    inputs = mf["inputs"]
    info = check_e12(ts, inputs, mf)
    rs = [classify(t, inputs[t["attempt"]["index"]]) for t in ts]
    ps = pairwise(rs)
    ab = ablate(rs)
    assert all(("V3" in r["released"]) == ("V4" in r["released"]) for r in rs)
    assert len([r for r in rs if r["gate"]]) == 110
    status = {}
    history_inputs = []
    for s in ["test", "e10", "e13"]:
        rr, snapshot = asyncio.run(tr.load(s))
        status[s] = tr.summarize(s, rr, snapshot)
        history_inputs.append(rr)
    e11_dir = E12.parent / "e11"
    e11 = read(ROOT / "experiments/structured_mechanisms_dev/review/e11_plan.json")
    status["e11"] = dict(
        plan=e11["key"],
        planned=e11["positions"],
        directory=e11_dir.exists(),
        manifest=(e11_dir / "manifest.json").exists(),
        completed=len(list(e11_dir.glob("slots/*/result.json"))),
        summary=(e11_dir / "summary.json").is_file(),
    )
    evidence = dict(
        study=info,
        review=review_check(ts, inputs),
        trace=status,
        history=history(*history_inputs),
        e12=counters(rs, ts),
        paired=paired_stats(ps),
    )
    return rs, ps, ab, evidence, archive_costs()


def csv_bytes(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def zipdata(files):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, body in files.items():
            z.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def generate():
    rs, ps, ab, evidence, budget = collect()
    products = {
        k + ".csv": csv_bytes(rows)
        for k, rows in dict(
            positions=rs,
            pairs=ps,
            validator=ab,
            summary=summary(rs),
            historical_costs=budget,
        ).items()
    }
    products["evidence.json"] = (
        json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    check_docs = (ROOT / "experiments/structured_mechanisms_dev/REVIEW.md").read_bytes()
    for n in (1, 2):
        files = {
            f"phase{n}.jsonl": (E12 / f"phase{n}.jsonl").read_bytes(),
            "REVIEW.md": check_docs,
        }
        if n == 1:
            files["blank.csv"] = (E12 / "blank.csv").read_bytes()
        products[f"Review_Phase_{n}.zip"] = zipdata(files)
    sources = [
        tr.score.TRACK2,
        tr.score.OUT / "results.zip",
        ROOT / "src/pipeline.py",
        ROOT / "src/storage.py",
        ROOT / "src/contracts.py",
        ROOT / "Track3_Closeout_20261212.md",
        ROOT / "RESEARCH_HANDOFF_20261212.md",
        ROOT / "experiments/RESEARCH_DECISIONS_20261212.md",
        ROOT / "experiments/structured_repair_dev/HANDOFF_AUDIT_20261212.json",
        *[
            E12 / k
            for k in (
                "manifest.json",
                "summary.json",
                "owner_map.json",
                "phase1.jsonl",
                "phase2.jsonl",
                "blank.csv",
            )
        ],
        *[
            ROOT / "runs/structured_repair_dev" / tr.DEV / k / "records.jsonl"
            for k in ("e10", "e13")
        ],
        *(ROOT / "runs").glob("*/comparison.json"),
        *(
            p
            for p in (ROOT / "runs").glob("*/*/summary.json")
            if p.parent.name != "e11"
        ),
        *(ROOT / "experiments/trace_audit_20261212").glob("*.py"),
        *(ROOT / "experiments/structured_mechanisms_dev/review").glob("*plan.json"),
        *(ROOT / "experiments/structured_mechanisms_dev").glob("*.md"),
        *(ROOT / "experiments/structured_repair_dev/e12_review_20261212").glob("*.csv"),
        *(HIST / "separate_phases").glob("*.zip"),
        *SUPP.glob("*.zip"),
        SUPP / "owner_crosswalk.csv",
        HIST / "owner_crosswalk.csv",
    ]
    products["inputs.sha256"] = "".join(
        f"{filehash(p)}  {p.relative_to(ROOT)}\n" for p in sorted(set(sources))
    ).encode()
    return products


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    mode = sys.argv[1:]
    if mode not in ([], ["--build"]):
        raise SystemExit(
            "Default verifies existing files. --build creates missing local audit outputs only."
        )
    write = set()

    def guard(event, args):
        if (
            event == "open"
            and args[2] & os.O_CREAT
            and str(args[0]) in write
            and args[2] & os.O_EXCL
        ):
            return
        check_offline.deny(event, args)

    sys.addaudithook(guard)
    products = generate()
    for k, v in products.items():
        p = HERE / k
        if mode and not p.exists():
            write.add(str(p))
            with p.open("xb") as f:
                f.write(v)
        assert p.read_bytes() == v, k
    print(
        "PASS: offline audit |",
        len(products),
        "artifacts verified | no online fallback",
    )


if __name__ == "__main__":
    main()
