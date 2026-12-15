"""Offline, writes only the new Dev assessment. Reuses the unchanged primary scorer."""

from intake import J, N, ROOT, read, rows, blob, once, m, v, sha, auth, I
from collections import Counter
import sys


def score(study):
    assert study in ["e11", "e12"]
    auth()
    home = J / (study + "_p2")
    root = (
        v.e11root() if study == "e11" else ROOT / "runs/structured_mechanisms_dev/e12"
    )
    manifest = read(root / "manifest.json")
    summary = read(root / "summary.json")
    bank = manifest["inputs"]
    rr = [read(root / f"slots/{i:04}/result.json") for i in range(summary["logical"])]
    assert m.digest(rr) == summary["rows_sha"] and len(rr) == m.N[study]
    amap = read(root / "owner_map.json")
    assert set(amap) - {None} == {x["key"] for x in rows(home / "final.csv")}
    table = {x["key"]: x for x in rows(home / "final.csv")}
    raw = rows(home / "comparison.csv")
    p1 = {x["key"]: x for x in rows(J / "e11_p1/final.csv")} if study == "e11" else {}
    grades = []
    for r in raw:
        key = r["key"]
        a = table[key]
        src = {**a, "note": a["basis"] + " | " + r["A_note"] + " | " + r["B_note"]}
        assert a["source"] != "pending"
        if p1:
            assert all(a[k] == p1[key][k] for k in ["correct", "supported"])
        grades.append(dict(alias=key, **{k: src[k] for k in m.scoring.COLUMNS}))
    once(home / "adjudicated.csv", v.textcsv(grades))
    g = m.scoring.labels(home / "adjudicated.csv", amap)
    bounds = m.scoring.unresolved(bank, rr, g)
    if bounds:
        once(home / "unresolved.json", blob(bounds))
        print(bounds)
        return
    stats = m.scoring.summarize(bank, rr, g)
    stats.update(
        raw_sha=summary["rows_sha"],
        protocol=summary["protocol"],
        ratings_sha=sha(home / "adjudicated.csv"),
        accounting=summary,
    )
    once(home / "analysis.json", blob(stats))
    analysis = []
    for alias, grade, r in zip(amap, g, rr, strict=True):
        label = table.get(alias, {})
        code = m.scoring.code(bank[r["index"]], r, grade)
        reason = ""
        if code["K"]:
            if label["misbinding"] != "no":
                reason = "misbinding"
            elif label["omission"] == "yes":
                reason = "missing_premise"
            elif label["polarity"] == "no" or label["false_support"] != "no":
                reason = "status_or_support_error"
            elif label["value_explanation_conflict"] != "no":
                reason = "conflict"
            elif (
                label["proof_complete"] == "yes"
                and label["open_changes_answer"] == "no"
            ):
                reason = "expression"
            else:
                reason = "other_or_uncertain"
        analysis.append(
            dict(
                ordinal=r["ordinal"],
                model=r["model"],
                arm=r["arm"],
                rep=r["rep"],
                family=r["family"],
                axis=r["axis"],
                variant=r["variant"],
                action=r["action"],
                case=r["payload"][:10],
                alias=alias or "",
                **code,
                K_mechanism=reason,
                actual_axis=label.get("axis", ""),
                false_support=label.get("false_support", ""),
                conflict=label.get("value_explanation_conflict", ""),
                source=label.get("source", ""),
                physical=r["physical"],
                held=r["held_nano"],
                cost=r["cost_nano"],
                receipt=r["receipt"],
            )
        )
    once(home / "positions.csv", v.textcsv(analysis))
    report = {}
    for model in ["pro", "flash"]:
        result = stats["models"][model]
        report[model] = dict(
            primary_flips=result["primary"]["flips"][stats["endpoint"]],
            net=result["signed_gain_by_family"],
            loo=result["leave_one_family_out_net"],
            flags=result["screening_flags"],
            by_round={
                i: z["flips"][stats["endpoint"]] for i, z in result["by_round"].items()
            },
        )
        for arm in "AB":
            data = [r for r in analysis if r["model"] == model and r["arm"] == arm]
            complete = result["all_positions"][arm]
            assert complete["D"] + complete["K"] + complete["O"] == complete["G"]
            sig = [r for r in data if r["K_mechanism"] == "expression"]
            sub = dict(
                positions=len(data),
                **{
                    k: complete[k]
                    for k in (
                        "C",
                        "G",
                        "K",
                        "D",
                        "O",
                        "strict",
                        "M",
                        "M_eligible",
                        "false_answer",
                        "raw_unsafe",
                        "error",
                        "unsupported",
                        "overrefusal",
                        "tokens",
                    )
                },
                K_breakdown=Counter(r["K_mechanism"] for r in data if r["K"]),
                expression_families=Counter(r["family"] for r in sig),
                distinct_signals=len({r["alias"] for r in sig}),
                signals_without_alternative_readings=Counter(
                    r["family"]
                    for r in sig
                    if r["case"] not in ["11964eee97", "7241317b85"]
                ),
                primary=result["primary"][arm][stats["endpoint"]],
                accounting=summary["by_model_arm"][model + arm],
                false_support=sum(r["false_support"] == "yes" for r in data),
                conflict=sum(r["conflict"] == "yes" for r in data),
            )
            if complete["D"]:
                sub["usd_per_D"] = (
                    sum(x["held"] + x["cost"] for x in data) / 1e9 / complete["D"]
                )
            report[model][arm] = sub
            print(
                model,
                arm,
                "primary",
                sub["primary"],
                "G K D strict",
                *[sub[k] for k in ("G", "K", "D", "strict")],
                sub["K_breakdown"],
                sub["expression_families"],
            )
        print(result["screening_flags"])
    if study == "e12":
        all_a = [
            x for x in analysis if x["arm"] == "A" and x["K_mechanism"] == "expression"
        ]
        prior = {
            x["ordinal"]
            for x in rows(I / "replayed_384.csv")
            if x["prior_signal"] == "1" and x["arm"] == "A"
        }
        current = {str(x["ordinal"]) for x in all_a}
        report["expression"] = dict(
            n=len(all_a),
            distinct=len(set(x["alias"] for x in all_a)),
            families=Counter(x["family"] for x in all_a),
            prior=sorted(prior),
            added=sorted(current - prior),
            removed=sorted(prior - current),
            leave_one_out={
                x["family"]: len(
                    set(y["family"] for y in all_a if y["family"] != x["family"])
                )
                for x in analysis
            },
        )
        print(report["expression"])
    else:
        for model in ("pro", "flash"):
            groups = [p for p in stats["paired"] if p["model"] == model]
            pairs = [p for p in groups if p["A"]["M"] != 1 and p["B"]["M"] == 1]
            metrics = stats["models"][model]
            report[model]["new_M_pairs"] = len(pairs)
            report[model]["protections"] = {
                k: metrics["all_positions"]["flips"][k]
                for k in [
                    "error",
                    "raw_unsafe",
                    "false_answer",
                    "unsupported",
                    "overrefusal",
                ]
            }
            report[model]["variants"] = {
                v: {
                    arm: {
                        k: t[arm][k]
                        for k in [
                            "D",
                            "misbound",
                            "false_answer",
                            "strict",
                            "error",
                            "overrefusal",
                        ]
                    }
                    for arm in "AB"
                }
                for v, t in metrics["variants"].items()
            }
    once(home / "summary.json", blob(report))


if __name__ == "__main__":
    score(sys.argv[1])
