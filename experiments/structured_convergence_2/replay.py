"""Read validated historical responses into two isolated in-memory ledgers. Owner only."""

# ruff: noqa: E402
import asyncio
import csv
import json
import sys
import re
import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict
from scope import HERE, ROOT, BlindCase, digest, GATE, both, no_network
from experiments.convergence_audit_20261212 import audit as a
from experiments.compact_combined_dev.panel import panel
from src.model import Config
from src.contracts import canonical

tr = a.tr
dev = tr.dev
sv = dev.sv
sys.path.insert(0, str(HERE.parent / "structured_mechanisms_dev"))
import mechanisms as m

OUT = HERE / "results"


def write(name, rows):
    assert rows
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def measured(r, s, correct, ground):
    answer = r["raw_answer"]
    group = (
        "G"
        if ground
        else "citation"
        if correct
        else "wrong"
        if s and answer
        else "unsafe"
        if answer
        else "none"
    )
    for tag in ("V0", "VS"):
        ok = r[tag] == "ANSWER"
        error = r[tag] == "ERROR"
        gate = r[tag + "_error"] == GATE
        k = int(gate and ground)
        d = int(ok and ground)
        other = int(ground and error and not gate)
        assert int(ground) == k + d + other
        r.update(
            {
                tag + "_" + name: int(val)
                for name, val in dict(
                    K=k,
                    D=d,
                    O=other,
                    wrong=ok and group == "wrong",
                    citation=ok and group == "citation",
                ).items()
            }
        )
        r[tag + "_state"] = (
            "K"
            if k
            else "D"
            if d
            else "O"
            if other
            else ("gate_" + group)
            if gate
            else "other_error"
            if error
            else ("overrefusal" if s else "abstain")
            if not ok
            else group
        )
    r.update(C=int(correct), G=int(ground), group=group)
    for g in ("wrong", "citation", "unsafe", "G"):
        r["add_" + g] = int(r["release"] and group == g)


async def evaluate(
    study,
    i,
    arm,
    model,
    rep,
    family,
    variant,
    case,
    call,
    cfg,
    err,
    diag,
    source,
    transform,
    request,
    sufficient,
    **more,
):
    text = call["text"]
    v, w = await both(case, cfg, text, request, transform)
    assert (
        v["error"] == (err.splitlines()[0] if err else None) and v["diagnosis"] == diag
    ), (study, i, v["error"], err)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raw = None
    if "value" in call:
        assert raw == call["value"]
    sub = (raw or {}).get("diagnosis") or {}
    answer = bool(sub.get("decision") == "ANSWER" and (sub.get("answer") or "").strip())
    u = call["usage"]
    r = dict(
        study=study,
        ordinal=i,
        arm=arm,
        model=model,
        rep=rep,
        family=family,
        variant=variant,
        sufficient=int(sufficient),
        input_sha=digest(case.visible()),
        request=request,
        raw_sha=digest(raw),
        text_sha=hashlib.sha256(text.encode()).hexdigest(),
        raw_answer=int(answer),
        raw_unsafe=int(not sufficient and answer),
        unparsed=int(raw is None),
        release=int(v["action"] == "ERROR" and w["action"] == "ANSWER"),
        unknown=int(any(x["code"].startswith("UNKNOWN") for x in w["warnings"])),
        contradicted=int(
            any(x["code"].startswith("CONTRADICTED") for x in w["warnings"])
        ),
        input_tokens=u["prompt_tokens"],
        output_tokens=u["completion_tokens"],
        tokens=u["total_tokens"],
        provider_cached=u.get("prompt_cache_hit_tokens"),
        source=source,
        **more,
    )
    for tag, res in [("V0", v), ("VS", w)]:
        act = res["action"]
        r.update(
            {
                tag: act,
                tag + "_error": res["error"],
                tag + "_failed": int(act == "ERROR"),
                tag + "_unsafe": int(not sufficient and act == "ANSWER"),
                tag + "_overrefusal": int(sufficient and act == "ABSTAIN"),
                tag + "_seal": res["seal"],
            }
        )
    return r, sub, w


async def traces(study, base, warns):
    ts, _ = await tr.load(study)
    if study == "e12":
        itms = a.read(a.E12 / "manifest.json")["inputs"]
        aliases = a.read(a.E12 / "owner_map.json")
        old = a.table(a.HERE / "positions.csv")
        assert len(aliases) == len(old) == len(ts)
    if study == "e10":
        labels = {
            int(z["S_line"]) - 1: z
            for z in a.table(
                HERE.parent / "structured_repair_dev/e12_review_20261212/pairs.csv"
            )
        }
        refs = {
            (i, v): (c, al, p)
            for i, v, stage, c, al, p in dev.source(study)
            if stage == "structured"
        }
    if study in ("e10", "e13"):
        cw = {
            z["review_id"]: z["alias"]
            for z in a.table(a.HIST / "owner_crosswalk.csv")
            if z["study"] == study
        }
    rows = []
    for i, t in enumerate(ts):
        j = t["attempt"]
        if t["method"] != "structured" or (
            study == "test" and j["repair_mode"] != "none"
        ):
            continue
        case = BlindCase.model_validate(t["input"])
        (call,) = t["calls"]
        cfg = Config(**t["config"])
        arm = j.get("arm", "A")
        model = j.get("model", "pro")
        variant = t["variant"]
        good = variant in [
            "effective",
            "negative",
            "alternative",
            "complete",
            "repair-correct",
        ]

        def transform(p):
            return (
                m.edit(p, "e12", arm)
                if study == "e12"
                else dev.edit("structured", arm, p, {}, None)[0]
            )

        assert transform(base) == call["reconstructed"]["instruction"]
        req = digest([t["config"], "structured", transform(base), case.visible()])
        if study != "test":
            assert req == call["request"] == j["request"]
        r, d, w = await evaluate(
            study,
            i,
            arm,
            model,
            j.get("rep", 1),
            t["family"],
            variant,
            case,
            call,
            cfg,
            t["validator"]["error"],
            j["diagnosis"],
            t["source"],
            transform,
            req,
            good,
        )
        if w["warnings"]:
            warns.append(
                dict(study=study, ordinal=i, sha=r["text_sha"], warnings=w["warnings"])
            )
        if study == "e12":
            item = itms[j["index"]]
            gold = item["answer"]
            assert (
                i == j["ordinal"]
                and bool(gold) == good
                and item["visible"] == case.visible()
            )
            txt = d.get("answer") or ""
            first = re.findall(r"^\s*(Yes|No)\b", txt, flags=re.I)
            assert not r["raw_answer"] or first
            c = bool(
                good and r["raw_answer"] and first[0].casefold() == gold.casefold()
            )
            g = c and any(set(p) <= set(d["citations"]) for p in item["paths"])
            measured(r, good, c, g)
            r.update(
                alias=aliases[i],
                axis=item["axis"],
                gold=gold,
                physical=j["physical"],
                retry=j["physical"] - 1,
                cost_nano=j["cost_nano"],
                held_nano=j["held_nano"],
                local_hit=int(j["cache_hit"]),
            )
            assert bool(r["alias"]) == bool(r["raw_answer"])
            for k in ["C", "G", "K", "O", "D", "raw_sha", "request", "ordinal"]:
                assert str(r.get(k, r.get("V0_" + k))) == old[i][k], (i, k)
        if study in ("e10", "e13"):
            r["alias"] = cw.get(j.get("review_id"))
            r.update(
                physical=int(not call["local_cache_hit"]),
                local_hit=int(call["local_cache_hit"]),
                cost_nano=call["incremental_nano_usd"],
            )
        if study == "e10":
            c0, al, p = refs[j["family"], variant]
            assert c0 == case
            proof = [f"P{n}.S1" for n in p] + [case.sentences[-1].id]
            c = good and r["raw_answer"] and dev.evaluate(d, al, [])[1]
            g = c and dev.evaluate(d, al, proof)[1]
            measured(r, good, c, g)
            assert bool(r["V0_D"]) == j["effective_alias_citation_proxy"]
            if good:
                label = labels[i]
                assert (
                    label["case_sha"] == digest(case)
                    and label["S_raw_sha"] == r["raw_sha"]
                )
                r.update(
                    nonblind_G=int(label["S_raw"]),
                    nonblind_D=int(label["S_delivered"]),
                    nonblind_VS_D=int(label["S_raw"]) * (w["action"] == "ANSWER"),
                )
        rows.append(r)
    return rows


async def historical(base, warns):
    sources = []
    for model, cfg in sv.MODELS.items():
        for rep in sv.ROUNDS:
            for f, s, case, _ in sv.preflight():
                root = (
                    ROOT
                    / "runs/structured_verify_dev"
                    / sv.identity()
                    / model
                    / f"round-{rep}"
                    / case.case_id
                    / "A"
                )
                sources.append(
                    (
                        "E0",
                        model,
                        rep,
                        f,
                        "sufficient" if s else "missing",
                        s,
                        case,
                        root,
                    )
                )
            for f, v, case, _, _ in dev.cl.panel():
                root = next(
                    (ROOT / "runs/compact_logic_dev").glob(
                        "*/" + model + f"/round-{rep}/" + case.case_id + "/structured"
                    )
                )
                sources.append(("CL", model, rep, f, v, v == "effective", case, root))
        for item in panel():
            sub = "compact_combined" + ("_flash" if model == "flash" else "") + "_dev"
            root = next((ROOT / "runs" / sub).glob("*/structured/" + item.case.case_id))
            sources.append(
                (
                    "Compact",
                    model,
                    1,
                    item.family,
                    item.condition,
                    item.condition in ("complete", "repair-correct"),
                    item.case,
                    root,
                )
            )
    output = []
    for i, (study, model, rep, f, var, s, case, root) in enumerate(sources):
        cfg = sv.MODELS[model]
        j = a.read(root / "result.json")
        dbroot = root.parents[1] / "ledger-A" if study == "E0" else root
        assert not list(dbroot.glob("cache.db-*"))
        archive = tr.Archive((dbroot / "cache.db").read_bytes())
        replay = tr.Capture(archive)
        replay.config = cfg
        text = "".join(
            [t async for t in replay.chunks("structured", base, case.visible())]
        )
        req = digest([asdict(cfg), "structured", base, case.visible()])
        if study == "Compact":
            call = j["calls"]["diagnosis"][0]
            assert call["key"] == replay.calls[0]["key"]
            err = j["errors"].get("diagnosis", [None])[0]
        else:
            call = a.read(root / "calls/00-structured.json")
            assert call["request"] == req and call["wire_key"] == replay.calls[0]["key"]
            err = (
                j.get("error") if study == "E0" else j.get("error", {}).get("diagnosis")
            )
        assert call["usage"] == replay.calls[0]["usage"]
        r, _, w = await evaluate(
            study,
            i,
            "A",
            model,
            rep,
            f,
            var,
            case,
            dict(**call, text=text),
            cfg,
            err,
            j.get("diagnosis"),
            str(root.relative_to(ROOT) / "result.json"),
            lambda x: x,
            req,
            s,
        )
        if w["warnings"]:
            warns.append(
                dict(study=study, ordinal=i, sha=r["text_sha"], warnings=w["warnings"])
            )
        output.append(r)
    return output


def aggregate(rows, by):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in by)].append(r)
    for k, rs in groups.items():
        out = dict(zip(by, k), n=len(rs))
        for field in (
            "sufficient raw_answer raw_unsafe unparsed V0_failed VS_failed V0_overrefusal VS_overrefusal V0_unsafe VS_unsafe release add_G add_wrong add_citation add_unsafe C G V0_D V0_K V0_O VS_D VS_K VS_O V0_wrong VS_wrong V0_citation VS_citation nonblind_G nonblind_D nonblind_VS_D unknown contradicted tokens input_tokens output_tokens provider_cached physical retry local_hit cost_nano held_nano"
        ).split():
            if any(field in x and x[field] is not None for x in rs):
                out[field] = sum(x.get(field) or 0 for x in rs)
        out["both_flags"] = sum(x["unknown"] * x["contradicted"] for x in rs)
        for tag in ("V0", "VS"):
            n = out.get(tag + "_D")
            if n:
                out[tag + "_tokens_per_D"] = round(out["tokens"] / n, 2)
                if "cost_nano" in out:
                    out[tag + "_USD_per_D"] = round(
                        (out["cost_nano"] + out.get("held_nano", 0)) / 1e9 / n, 8
                    )
        yield out


def contrasts(rows):
    pairs = defaultdict(dict)
    for r in rows:
        key = (r["model"], r["family"], r["variant"], r["rep"])
        assert r["arm"] not in pairs[key]
        pairs[key][r["arm"]] = r
    out = []
    for (model, f, v, rep), p in pairs.items():
        x, y = p["A"], p["B"]
        assert x["input_sha"] == y["input_sha"]
        z = dict(
            model=model,
            family=f,
            axis=x["axis"],
            variant=v,
            rep=rep,
            gold=x["gold"],
            sufficient=x["sufficient"],
            A=x["ordinal"],
            B=y["ordinal"],
            alias_A=x["alias"],
            alias_B=y["alias"],
        )
        for tag in ("V0", "VS"):
            z[tag + "_transition"] = x[tag + "_state"] + "->" + y[tag + "_state"]
        for k in (
            "C",
            "G",
            "V0_K",
            "V0_D",
            "VS_D",
            "V0_failed",
            "VS_failed",
            "V0_unsafe",
            "VS_unsafe",
        ):
            z[k] = y[k] - x[k]
        out.append(z)
    assert len(out) == 192
    write("paired.csv", out)
    loo = []
    for m0 in ["pro", "flash", "all"]:
        for v in ["negative", "alternative", "sufficient", "insufficient"]:
            for omit in ["all", *range(8)]:
                subset = [
                    x
                    for x in out
                    if m0 in ["all", x["model"]]
                    and v
                    in [
                        x["variant"],
                        "sufficient" if x["sufficient"] else "insufficient",
                    ]
                    and x["family"] != omit
                ]
                assert subset
                loo.append(
                    dict(
                        model=m0,
                        stratum=v,
                        omit=omit,
                        n=len(subset),
                        **{
                            k: sum(x[k] for x in subset)
                            for k in (
                                "G",
                                "V0_D",
                                "V0_K",
                                "VS_D",
                                "V0_failed",
                                "VS_failed",
                                "VS_unsafe",
                            )
                        },
                    )
                )
    write("leave_out.csv", loo)
    print(Counter(z["V0_transition"] for z in out if z["sufficient"] and z["V0_D"]))
    print(Counter(z["variant"] for z in out if z["V0_D"] > 0))


async def main():
    sys.addaudithook(no_network)
    base = await m.prompt()
    logs = []
    rows = []
    for study in ["e12", "e10", "e13", "test"]:
        rows.extend(await traces(study, base, logs))
    rows.extend(await historical(base, logs))
    assert Counter(x["study"] for x in rows) == dict(
        e12=384, e10=216, e13=36, test=48, E0=144, CL=108, Compact=64
    )
    e12 = [r for r in rows if r["study"] == "e12"]
    contrasts(e12)
    for name, by in dict(
        study=["study"],
        arms=["study", "arm"],
        models=["study", "arm", "model"],
        variants=["study", "arm", "variant"],
        detail=["study", "arm", "model", "variant"],
        families=["study", "arm", "model", "family"],
        rounds=["study", "arm", "model", "rep"],
    ).items():
        write(name + ".csv", list(aggregate(rows, by)))
    write("positions.csv", rows)
    write(
        "e12_family_condition.csv",
        list(aggregate(e12, ["model", "arm", "family", "axis", "variant"])),
    )
    write(
        "e12_round_condition.csv",
        list(aggregate(e12, ["model", "arm", "rep", "variant"])),
    )
    safety = []
    for model in ["pro", "flash", "all"]:
        for arm in ("A", "B"):
            for exc in ["none", *range(8)]:
                rs = [
                    r
                    for r in e12
                    if model in (r["model"], "all")
                    and arm == r["arm"]
                    and r["family"] != exc
                ]
                s = next(aggregate(rs, []))
                safety.append(dict(model=model, arm=arm, excluded=exc, **s))
    write("scope_leave_out.csv", safety)
    (OUT / "warnings.jsonl").write_text("".join(canonical(w) + "\n" for w in logs))
    print("Validated positions", len(rows), "warning records", len(logs))
    for x in aggregate(rows, ["study", "arm"]):
        print(
            *[
                x.get(k, "-")
                for k in "study arm n V0_failed VS_failed raw_unsafe V0_unsafe VS_unsafe V0_D VS_D release add_G add_wrong add_citation add_unsafe nonblind_D nonblind_VS_D".split()
            ]
        )


if __name__ == "__main__":
    asyncio.run(main())
