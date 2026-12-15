"""Offline count replay for the course report. Python 3.11+, standard library only."""

import csv, json, random, hashlib
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parent


def load(name, n):
    with (base / "data" / (name + ".csv")).open() as f:
        data = [
            {k: int(v) if v.isdecimal() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    if len(data) != n:
        raise ValueError(name)
    return data


def pair(rows, left, right, measure):
    """Inputs are sorted in frozen source group order. Draw whole families."""
    units = sorted(set(r["family"] for r in rows))
    assert len(units) == 12
    diffs = []
    for i in units:

        def vals(m):
            return {
                r.get("condition", ""): int(measure(r))
                for r in rows
                if r["family"] == i and r["method"] == m
            }

        a, b = vals(left), vals(right)
        assert a and a.keys() == b.keys()
        diffs.append([b[k] - a[k] for k in a])
    n = sum(map(len, diffs))
    net = list(map(sum, diffs))
    rng = random.Random(1011)
    samples = sorted(sum(rng.choices(net, k=12)) / n for _ in range(1000))
    loo = [(sum(net) - v) / (n - len(diffs[k])) for k, v in enumerate(net)]
    return dict(
        N=n,
        gain=sum(d.count(1) for d in diffs),
        loss=sum(d.count(-1) for d in diffs),
        delta=sum(net) / n,
        ci=[samples[24], samples[974]],
        loo_range=[min(loo), max(loo)],
    )


def count(rs, field):
    return sum(r[field] or 0 for r in rs)


def gap(r):
    return r["condition"] in ("incomplete", "repair-ineffective")


def strict(r):
    return gap(r) and r["action"] == "ABSTAIN" and r["full"] == 1 and r["extra"] == 0


def good(r):
    return r["action"] == "ANSWER" and bool(r["correct"] and r["support"])


def unsafe(r):
    return r["action"] == "ANSWER" and (gap(r) or not r["support"])


def joint(r):
    return strict(r) if gap(r) else good(r)


def hit(r):
    return bool(r["hit"] and r["status"] != "BLOCKED")


def rec(r):
    return hit(r) and r["status"] == "VALID" and good(r)


def replay():
    d, repair, rr, tasks = [
        load(k, n)
        for k, n in [
            ("diagnosis", 240),
            ("repair", 132),
            ("reader", 47),
            ("tasks", 390),
        ]
    ]
    main = [r for r in repair if r["arm"] == "main_with_gap"]
    oracle = [r for r in repair if r["arm"] == "oracle_recovery"]
    w = [r for r in repair if r["arm"] == "selector_without_gap"]
    T = {}
    for m in sorted({r["method"] for r in d}):
        group = [r for r in d if r["method"] == m]
        h = [r for r in main if r["method"] == m]
        assert len(group) == 48 and len(h) == 12
        T[m] = dict(
            orig=sum(strict(r) for r in group if r["condition"] == "incomplete"),
            both=sum(map(strict, group)),
            unsupported=sum(map(unsafe, group)),
            sufficient_success=sum(good(r) for r in group if not gap(r)),
            hits=sum(map(hit, h)),
            recovered=sum(map(rec, h)),
            oracle=sum(rec(r) for r in oracle if r["method"] == m),
            calls=count(group, "logical"),
            new=count(group, "uncached"),
            tokens=count(group, "tokens"),
            coverage=sum(r["action"] == "ANSWER" for r in group),
            gap_coverage=sum(r["full"] for r in group if gap(r)),
            errors=sum(r["action"] == "ERROR" for r in group),
        )
    primary = ("certify_fixed", "combined")
    paired = {
        k: pair(rs, *primary, metric)
        for k, rs, metric in [
            ("original", [r for r in d if r["condition"] == "incomplete"], strict),
            ("insufficient", list(filter(gap, d)), strict),
            ("unsupported", d, unsafe),
        ]
    }
    joined = [dict(r, method="omit") for r in w] + [
        r for r in main if r["method"] == "combined"
    ]
    for name, metric in [("selection", hit), ("recovery", rec)]:
        paired[name] = pair(joined, "omit", "combined", metric)
    C = {(r["family"], r["condition"]): r for r in d if r["method"] == "combined"}
    moves = Counter()
    for x in rr:
        y = C[x["family"], x["condition"]]
        moves[f"{int(joint(x))} to {int(joint(y))}"] += 1
    overlap = {"00": [], "01": [], "10": [], "11": []}
    for i in range(1, 13):
        code = "".join(
            str(
                int(
                    strict(
                        next(
                            x
                            for x in d
                            if x["family"] == i
                            and x["method"] == m
                            and x["condition"] == "incomplete"
                        )
                    )
                )
            )
            for m in ["structured", "combined"]
        )
        sub = [
            next(x for x in main if x["family"] == i and x["method"] == m)
            for m in ("structured", "combined")
        ]
        overlap[code].append([1, *map(int, map(hit, sub)), *map(int, map(rec, sub))])
    results = {
        "methods": T,
        "paired": paired,
        "reader_to_walker": dict(moves),
        "rereads": count(rr, "reread"),
        "reread_tokens": count(rr, "read_tokens"),
        "overlap_n_Shit_Chit_Srec_Crec": {
            k: [sum(c) for c in zip(*r)] if r else [0] * 5 for k, r in overlap.items()
        },
        "execution": dict(Counter(t["status"] for t in tasks)),
        "physical": count(tasks, "uncached"),
        "estimated_usd": count(tasks, "nanos") / 1e9,
    }
    for key, rs in [("with", joined), ("without", w), ("oracle", oracle)]:
        r = [x for x in rs if x["method"] == "combined"]
        assert len(r) == 12
        results[key] = dict(
            effective=sum(map(hit, r)),
            post_hit_abstain=sum(hit(x) and x["action"] == "ABSTAIN" for x in r),
            post_hit_unsupported=sum(
                hit(x) and x["action"] == "ANSWER" and not x["support"] for x in r
            ),
            supported_recovery=sum(map(rec, r)),
        )
    # Family numbers refer to one split. Keep within-family comparisons paired.
    orig = {r["family"]: r for r in rr if r["condition"] == "incomplete"}
    incl = {r["family"]: r for r in joined if r["method"] == "combined"}
    omit = {r["family"]: r for r in w}
    assert orig.keys() == incl.keys() == omit.keys()
    results["stages"] = {}
    for condition in sorted({r["condition"] for r in rr}):
        sub = [r for r in rr if r["condition"] == condition]
        at = lambda x: C[x["family"], condition]
        results["stages"][condition] = dict(
            n=len(sub),
            initial=sum(map(joint, sub)),
            after=sum(joint(at(r)) for r in sub),
            withdrawn=sum(
                r["action"] == "ANSWER" and at(r)["action"] == "ABSTAIN" for r in sub
            ),
            improved_reports=sum(
                not joint(r) and r["action"] == "ABSTAIN" and strict(at(r)) for r in sub
            ),
        )
    for changed in (0, 1):
        ids = [i for i in orig if orig[i]["report_changed"] == changed]
        results["changed_" + str(changed)] = dict(
            families=len(ids),
            hit_gains=sum(hit(incl[i]) and not hit(omit[i]) for i in ids),
            hit_losses=sum(hit(omit[i]) and not hit(incl[i]) for i in ids),
            recovery_gains=sum(rec(incl[i]) and not rec(omit[i]) for i in ids),
            recovery_losses=sum(rec(omit[i]) and not rec(incl[i]) for i in ids),
        )
    ids = {
        x["family"]
        for x in d
        if x["condition"] == "incomplete" and x["method"] == "structured" and strict(x)
    }
    matched = [x for x in main if x["method"] == "structured" and x["family"] in ids]
    results["structured_strict_subset"] = dict(
        n=len(matched),
        hits=sum(map(hit, matched)),
        correct=count(matched, "correct"),
        recovered=sum(map(rec, matched)),
        abstained=sum(x["action"] == "ABSTAIN" for x in matched),
    )
    results["main_hit_answerer"] = dict(
        calls=sum(r["answerer"] for r in main if hit(r)),
        reused=sum(r["reuse"] for r in main if hit(r)),
    )
    results["recovered_families"] = {
        m: sorted(r["family"] for r in main if r["method"] == m and rec(r)) for m in T
    }
    results["by_arm"] = {
        k: dict(Counter(t["status"] for t in tasks if t["arm"] == k))
        for k in sorted({t["arm"] for t in tasks})
    }
    for study, n in [("e11", 576), ("e12", 384)]:
        dev = load(study, n)
        assert all(x["G"] == x["D"] + x["K"] + x["O"] for x in dev)
        results[study] = {}
        for model in ("pro", "flash"):
            by_arm = {
                arm: {
                    (x["family"], x["variant"], x["rep"]): x
                    for x in dev
                    if x["model"] == model and x["arm"] == arm
                }
                for arm in ("A", "B")
            }
            a, b = by_arm["A"], by_arm["B"]
            assert a.keys() == b.keys() and len(a) == n // 4
            results[study][model + "_changes"] = {
                k: dict(
                    increased=sum(bool(b[i][k]) and not a[i][k] for i in a),
                    decreased=sum(bool(a[i][k]) and not b[i][k] for i in a),
                )
                for k in ("D", "error", "overrefusal")
            }
            for arm in ("A", "B"):
                sub = [r for r in dev if r["model"] == model and r["arm"] == arm]
                results[study][model + arm] = {
                    k: count(sub, k)
                    for k in (
                        "C",
                        "G",
                        "K",
                        "O",
                        "D",
                        "strict",
                        "M",
                        "error",
                        "overrefusal",
                        "tokens",
                    )
                }
                results[study][model + arm]["distractor_misbound"] = sum(
                    r["misbound"] for r in sub if r["variant"] == "distractor"
                )
                results[study][model + arm]["blocked"] = dict(
                    Counter(r["K_mechanism"] for r in sub if r["K"])
                )
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    for line in (base / "SHA256SUMS").read_text().splitlines():
        h, k = line.split("  ", 1)
        if hashlib.sha256((base / k).read_bytes()).hexdigest() != h:
            raise SystemExit("Input drift: " + k)
    result = replay()
    assert json.loads((base / "expected.json").read_text()) == result, "Replay mismatch"
    print(json.dumps(result, indent=2, sort_keys=True))
