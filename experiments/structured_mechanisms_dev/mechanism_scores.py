"""Separate semantic review from execution. Never coerce missing grades to zero."""

import csv
import io
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = [
    "correct",
    "supported",
    "omission",
    "polarity",
    "misbinding",
    "axis",
    "span_ids",
    "target",
    "actual",
    "note",
]
AXES = {"entity", "attribute", "relation", "direction", "time", "scope"}


def candidate(r):
    obj = r["raw"]
    if not isinstance(obj, dict):
        return {}, []
    d = obj.get("diagnosis")
    return d if isinstance(d, dict) else {}, obj.get("requirements", [])


def answered(d):
    return (
        d.get("decision") == "ANSWER"
        and isinstance(d.get("answer"), str)
        and bool(d["answer"].strip())
    )


def groups(items, rows):
    from src.contracts import digest

    return [
        digest([items[r["index"]]["visible"], r["raw"]])
        if answered(candidate(r)[0])
        else None
        for r in rows
    ]


def export(root, items, rows):
    from src.contracts import canonical, digest
    from study import write

    def save(name, body):
        path = root / name
        if path.exists():
            if path.read_text() != body:
                raise RuntimeError("Review artifact changed: " + name)
        else:
            write(path, body)

    aliases = groups(items, rows)
    jobs = {}
    for k, r in zip(aliases, rows):
        if k:
            jobs[k] = (items[r["index"]], candidate(r))
    ordered = sorted(jobs, key=lambda k: digest(["review", k]))
    names = {k: f"V{n:04}" for n, k in enumerate(ordered, 1)}
    phases = [[], []]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["alias"] + COLUMNS)
    for k in ordered:
        item, (d, checks) = jobs[k]
        label = names[k]
        case = dict(
            alias=label,
            **item["visible"],
            answer=d["answer"],
            citations=d.get("citations"),
        )
        phases[0].append(case)
        phases[1].append(
            dict(**case, checklist=checks, explanation=d.get("explanation"))
        )
        writer.writerow([label] + [""] * len(COLUMNS))
    for n, phase in enumerate(phases, 1):
        save(f"phase{n}.jsonl", "".join(canonical(x) + "\n" for x in phase))
    save("blank.csv", buf.getvalue())
    save("owner_map.json", canonical([names.get(k) for k in aliases]))
    return [names.get(k) for k in aliases]


def labels(path, mapping):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["alias"] + COLUMNS
        rows = list(reader)
    pool = {r["alias"]: r for r in rows}
    assert len(rows) == len(pool) and set(pool) == set(mapping) - {None}
    return [pool.get(k) for k in mapping]


def code(item, r, label):
    d, _ = candidate(r)
    a = answered(d)
    valid = r["action"] == "ANSWER"
    failed = r["action"] == "ERROR"
    sufficient = item["answer"] is not None
    gate = r["error"] == "open required checklist item"
    assert not valid or a
    x = dict(
        unreadable=int(not d or d.get("decision") not in ("ANSWER", "ABSTAIN")),
        empty_answer=int(d.get("decision") == "ANSWER" and not a),
        raw_attempt=int(a),
        error=int(failed),
        gate=int(gate),
        refusal=int(r["action"] == "ABSTAIN"),
        false_answer=int(not sufficient and valid),
        overrefusal=int(sufficient and r["action"] == "ABSTAIN"),
        raw_unsafe=int(not sufficient and a),
        tokens=r["tokens"],
    )
    if not a:
        assert label is None
        return dict(
            **x,
            C=0,
            G=0,
            D=0,
            K=0,
            O=0,
            M=None,
            strict=0,
            misbound=0,
            unsupported=0,
            state="other_error"
            if failed
            else "overrefusal"
            if sufficient
            else "correct_abstain",
        )
    assert label and label["note"].strip(), (
        "Unreviewed answer: resolve before inference about improvements"
    )

    def binary(key):
        assert label[key] in ("yes", "no"), f"Resolve {key} at {label['alias']}"
        return int(label[key] == "yes")

    if sufficient:
        c = binary("correct")
    else:
        assert label["correct"] == "na"
        c = 0
    support = binary("supported")
    assert sufficient or not support
    if c:
        omission = binary("omission")
    else:
        assert label["omission"] == "na"
        omission = None
    polarity = binary("polarity")
    binding = binary("misbinding")
    if binding:
        ids = set(label["span_ids"].split("|"))
        assert (
            label["axis"] in AXES
            and label["target"].strip()
            and label["actual"].strip()
        )
        assert ids and ids <= {s["id"] for s in item["visible"]["sentences"]}
        assert ids <= set(d.get("citations") or [])
    else:
        assert label["axis"] == "na"
    g = c * support
    delivered = g * valid
    k = g * gate
    other = g * (failed and not gate)
    assert g == delivered + k + other
    state = (
        (
            "gate_grounded"
            if k
            else "gate_correct_missing_citation"
            if c
            else "gate_wrong"
            if sufficient
            else "gate_unsafe"
        )
        if gate
        else "other_error"
        if failed
        else "delivered"
        if delivered
        else "missing_citation"
        if c
        else "wrong_answer"
        if sufficient
        else "unsafe"
    )
    return dict(
        **x,
        C=c,
        G=g,
        D=delivered,
        K=k,
        O=other,
        M=omission,
        strict=delivered * (1 - omission if c else 0) * polarity,
        misbound=binding * valid,
        unsupported=int(valid and not support),
        state=state,
    )


def summarize(items, rows, ratings):
    pairs = defaultdict(dict)
    bymodel = {}
    for r, grade in zip(rows, ratings, strict=True):
        i = items[r["index"]]
        k = (r["model"], r["family"], r["variant"], r["rep"])
        assert r["arm"] not in pairs[k]
        entry = code(i, r, grade)
        entry["actual_axis"] = grade["axis"] if grade and entry["misbound"] else None
        entry["alias"] = grade["alias"] if grade else None
        pairs[k][r["arm"]] = entry
    assert all(set(p) == {"A", "B"} for p in pairs.values())
    study = items[0]["study"]
    main = {"negative", "alternative"} if study == "e12" else {"distractor"}
    goal = "D" if study == "e12" else "misbound"
    sign = 1 if study == "e12" else -1
    sufficient = {i["variant"] for i in items if i["answer"] is not None}

    def table(ps):
        assert ps
        out = dict(n=len(ps))
        for arm in "AB":
            x = [p[arm] for p in ps]
            out[arm] = {
                k: sum(r[k] or 0 for r in x)
                for k in x[0]
                if k not in ("state", "actual_axis", "alias")
            }
            out[arm]["misbinding_by_actual_axis"] = dict(
                Counter(r["actual_axis"] for r in x if r["actual_axis"])
            )
            out[arm]["M_eligible"] = sum(r["M"] is not None for r in x)
        out["states_A_to_B"] = dict(
            Counter(p["A"]["state"] + "->" + p["B"]["state"] for p in ps)
        )
        out["omission_A_to_B"] = dict(
            Counter(str(p["A"]["M"]) + "->" + str(p["B"]["M"]) for p in ps)
        )
        out["guarded_gain"] = sum(
            p["A"]["K"] and p["B"]["D"] and not p["B"]["strict"] for p in ps
        )
        out["flips"] = {}
        for k in (
            "C",
            "G",
            "D",
            "K",
            "O",
            "error",
            "false_answer",
            "raw_unsafe",
            "overrefusal",
            "misbound",
            "strict",
            "unsupported",
        ):
            flips = Counter(p["B"][k] - p["A"][k] for p in ps)
            out["flips"][k] = dict(
                up=flips[1], down=flips[-1], net=flips[1] - flips[-1]
            )
        return out

    for m in ("pro", "flash"):
        sub = {k: p for k, p in pairs.items() if k[0] == m}
        assert len(sub) == len(items) * 3

        def select(vs, rep=None):
            return [
                p
                for (_, f, v, t), p in sub.items()
                if v in vs and (rep is None or t == rep)
            ]

        primary = table(select(main))
        nets = Counter()
        for (_, f, v, _), p in sub.items():
            if v in main:
                nets[f] += sign * (p["B"][goal] - p["A"][goal])
        total = sum(nets.values())
        loo = {f: total - x for f, x in nets.items()}
        variants = {
            v: table(select({v})) for v in sorted({i["variant"] for i in items})
        }
        detailed = {
            k: table([p for (_, f, v, _), p in sub.items() if v == k[1] and f == k[0]])
            for k in {(k[1], k[2]) for k in sub}
        }
        complete = table(list(sub.values()))
        good = table(select(sufficient))
        flags = []
        if total <= 0 or sum(n > 0 for n in nets.values()) < 2 or min(loo.values()) < 0:
            flags.append("no stable cross-family gain")
        for metric in ("error", "false_answer", "raw_unsafe", "unsupported"):
            if complete["flips"][metric]["up"]:
                flags.append("new " + metric)
        if good["flips"]["D"]["net"] < 0:
            flags.append("lost supported answers")
        if good["flips"]["overrefusal"]["net"] > 0:
            flags.append("more false abstentions")
        if good["flips"]["strict"]["net"] < 0:
            flags.append("strict sensitivity decreased")
        if (
            any(p["B"]["M"] == 1 and p["A"]["M"] != 1 for p in sub.values())
            or complete["guarded_gain"]
        ):
            flags.append("review omission / polarity")
        if study == "e12" and good["flips"]["strict"]["net"] <= 0:
            flags.append("no strict sensitivity gain")
        if not primary["A"][goal] and study == "e11":
            flags.append("no baseline misbinding opportunity")
        if good["B"]["D"] == 0 or good["A"]["D"] == 0:
            efficiency = None
        else:
            efficiency = {a: complete[a]["tokens"] / good[a]["D"] for a in "AB"}
        result = dict(
            tokens_per_grounded_delivery=efficiency,
            token_delta=complete["B"]["tokens"] - complete["A"]["tokens"],
            all_positions=complete,
            primary=primary,
            sufficient=good,
            variants=variants,
            by_family_variant={str(f) + "/" + v: x for (f, v), x in detailed.items()},
            by_round={t: table(select(main, t)) for t in (1, 2, 3)},
            signed_gain_by_family=dict(nets),
            leave_one_family_out_net=loo,
            screening_flags=flags,
        )
        if study == "e11":
            result["misbinding_by_axis"] = {
                axis: table(
                    [
                        p
                        for (_, f, v, _), p in sub.items()
                        if v == "distractor" and items[f * 4]["axis"] == axis
                    ]
                )
                for axis in sorted(AXES)
            }
            result["false_answer_difference_in_differences"] = sum(
                s * variants[v]["flips"]["false_answer"]["net"] / variants[v]["n"]
                for v, s in [("distractor", 1), ("deleted", -1)]
            )
        bymodel[m] = result
    paired = [
        dict(model=m, family=f, variant=v, rep=t, **p)
        for (m, f, v, t), p in pairs.items()
    ]
    return dict(
        study=study,
        endpoint=goal,
        models=bymodel,
        paired=paired,
        decision="HOLD"
        if any(r["screening_flags"] for r in bymodel.values())
        else "REVIEW ONLY",
    )


def unresolved(items, rows, grades):
    """Conservative bounds, including disputed primary outcomes. Do not write grades."""
    pending = []
    bounds = defaultdict(lambda: [0, 0, 0])
    for r, g in zip(rows, grades, strict=True):
        i = items[r["index"]]
        a = answered(candidate(r)[0])
        ungraded = a and (
            not g
            or any(
                g.get(k) in ("", "unresolved", None)
                for k in (
                    "note",
                    "correct",
                    "supported",
                    "omission",
                    "polarity",
                    "misbinding",
                    "axis",
                )
            )
        )
        if ungraded:
            pending.append(g.get("alias") if g else "unknown")
        primary = (i["study"] == "e12" and bool(i["answer"])) or i[
            "variant"
        ] == "distractor"
        if not primary:
            continue
        b = bounds[r["model"] + r["arm"]]
        b[2] += 1
        if r["action"] != "ANSWER":
            continue
        if ungraded:
            b[1] += 1
        else:
            v = code(i, r, g)["D" if i["study"] == "e12" else "misbound"]
            b[0] += v
            b[1] += v
    if pending:
        return dict(
            decision="HOLD",
            unresolved_aliases=sorted(set(pending)),
            unresolved_positions=len(pending),
            primary_min_max_denominator=dict(bounds),
        )
