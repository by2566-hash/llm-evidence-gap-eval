"""Read-only owner audit. Stdout only. Never use as blind review material."""

# ruff: noqa: E402  (project imports follow repository path setup)
import argparse
import asyncio
import json
import sqlite3
import sys
import hashlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "scripts"),
    str(ROOT / "experiments/structured_repair_dev"),
]
from src.contracts import BlindCase, digest
from src.model import Config, Model
from src.pipeline import Runner
from src.storage import Ledger
import live_dev as dev
import score_luna_a as score

SEALED = "99689ab2a7fefe32a6ed83689b734e72b2e30d9d06b4b67970dee2707c98b30c"
DEV = "421fb2216b9eb834d90e6f7504d5963279f5c10a34870e2003ea5420e4145df5"
PROTOCOL = {
    "e12": "be0aa0ff9d156e56adf7fc7dbac7b71345f4a1d64356b9526802c98552e46c3b",
    "e11": "5c618757ade589d9445c5055cd3e85e14b41357dffbe70e4a3db37551312a45e",
}
CFG = Config(model="deepseek-v4-pro", release_tag="DeepSeek-V4-Pro")


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(p):
    return json.loads(p.read_bytes())


def lines(blob):
    return [json.loads(x) for x in blob.splitlines() if x.strip()]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def memory(blob):
    # Sealed, checkpointed snapshots only. Change WAL header flags in RAM only.
    check(blob[:16] == b"SQLite format 3\0", "not SQLite")
    db = sqlite3.connect(":memory:")
    db.deserialize(blob[:18] + b"\1\1" + blob[20:])
    db.execute("PRAGMA query_only=ON")
    return db


class Archive:
    seal = Ledger.seal
    open_seal = Ledger.open_seal

    def __init__(self, blob):
        db = memory(blob)
        try:
            self.cache = {
                k: json.loads(r) for k, r in db.execute("select key,reply from cache")
            }
            self.stages = {
                (s, k): json.loads(r)
                for s, k, r in db.execute("select name,key,payload from stage")
            }
        finally:
            db.close()
        for (s, k), r in self.stages.items():
            check(
                r["key"] == k and r["sha256"] == digest([s, k, r["data"]]),
                "stage mismatch",
            )

    def cached(self, key):
        return self.cache[key]

    def read(self, s, k):
        return self.stages[s, k]

    def write(self, s, k, data):
        # Runner's commit is a comparison against the existing immutable stage.
        rec = self.read(s, k)
        check(rec["data"] == data, f"stage replay drift {s} {k}")
        self.events.append(dict(stage=s, **rec))
        return rec


class Capture(Model):
    def __init__(self, archive):
        super().__init__(archive, CFG, object())
        self.requests = {}

    async def chunks(self, stage, instruction, payload, *, lines=False):
        async for text in super().chunks(stage, instruction, payload, lines=lines):
            key = self.calls[-1]["key"]
            self.requests[key] = dict(
                instruction=instruction, payload=payload, lines=lines
            )
            yield text


def judge_table(z):
    path = score.OUT / "results.zip"
    check(sha(path.read_bytes()) == SEALED, "scoring archive drift")
    with ZipFile(path) as j:
        mapping = json.loads(j.read("mapping.json"))
        grades = lines(j.read("ratings.jsonl"))
        attempts = lines(j.read("attempts.jsonl"))
    check(
        digest(mapping) == score.MAPPING and len(mapping) == len(grades) == 307,
        "judge mapping",
    )
    mats = score.prepare(
        *(
            lines(z.read(p))
            for p in [
                "grading/test_rating_requests.jsonl",
                "step2/preview_test/blind/cases.jsonl",
                "step2/preview_test/postseal/pools.jsonl",
                "private/test_review_20261208/references.jsonl",
            ]
        )
    )
    receipts = {}
    for a in attempts:
        key = a["body"]
        rec = json.loads(a["receipt"])
        check(
            a["status"] == "received"
            and key not in receipts
            and digest(rec) == a["checksum"]
            and rec["request_sha256"] == key
            and score.charge(rec) == a["cost"],
            "bad judge receipt",
        )
        receipts[key] = {**a, "receipt": rec}
    counts = Counter(mapping.values())
    check(
        set(receipts) == set(mapping.values()) - {None}
        and len(receipts) == 203
        and counts[None] == 31,
        "judge counts",
    )
    table = {}
    for g in grades:
        k = g["key"]
        body = score.request(mats[k])
        h = mapping[k]
        check(
            (digest(body) if body else None) == h and k not in table,
            "judge input drift",
        )
        a = receipts.get(h, {})
        grade = score.LUNA.read_grade(mats[k], body, a.get("receipt"))
        check(
            grade["status"] == "valid" and grade["fields"] == g["rating"],
            "rating drift",
        )
        table[k] = dict(
            key=k,
            source="Luna A" if h else "deterministic",
            body_sha=h,
            logical_keys_for_body=counts[h] if h else None,
            request=body,
            attempt=a or None,
            rating=g["rating"],
            reference=mats[k][2].model_dump(mode="json"),
            gate="DEV_NO_GO / CAL-07 owner exception",
        )
    return table


async def frozen_row(r, arm, case, pool, archive, grades, family, variant):
    archive.events = []
    model = Capture(archive)
    runner = Runner(model)
    method = r["method"]
    check(r["input_sha256"] == digest(case), "input drift")
    error = None
    stage = "diagnosis"
    try:
        run, d = await runner.run(case, method, allow_edit=r["allow_edit"])
        check(
            run == r["run_id"] and d.model_dump(mode="json") == r["diagnosis"],
            "diagnosis drift",
        )
        if pool:
            stage = "selection" if r["repair_mode"] == "selector" else "repair"
            sk, opt = await runner.select(
                run,
                case,
                lambda: pool,
                with_gap=r.get("with_gap", True),
                oracle_option_id=r.get("oracle_option_id"),
            )
            check(
                sk == r["selection_key"]
                and opt == r.get("selection", r.get("oracle_option_id")),
                "selection drift",
            )
            stage = "repair"
            answer = await runner.answer_selected(case, sk)
            check(answer.model_dump(mode="json") == r["repair"], "repair drift")
    except (ValueError, ExceptionGroup) as exc:
        while isinstance(exc, ExceptionGroup):
            exc = exc.exceptions[0]
        check(
            isinstance(exc, ValueError)
            and type(exc).__name__ == r.get("error_type")
            and stage == r.get("error_stage"),
            "new failure " + str(exc)[:120],
        )
        error = str(exc)
        check(error == r["error"], "failure detail drift " + error[:120])
    check((error is None) == (r["attempt_status"] == "VALID"), "status drift")
    check(
        Counter(c["key"] for c in model.calls) == Counter(c["key"] for c in r["calls"]),
        "call set drift",
    )
    calls = []
    for c in r["calls"]:
        reply = archive.cache[c["key"]]
        check(
            all(c[k] == v for k, v in reply["meta"].items()), "call metadata mismatch"
        )
        calls.append(
            {**c, "reconstructed": model.requests[c["key"]], "text": reply["text"]}
        )
    judged = {}
    if not arm.startswith("probes") and r.get("diagnosis"):

        def attach(name, out, kind="diagnosis", option=None):
            k = digest([run, case.case_id, kind, option, out])
            judged[name] = grades[k]

        attach("diagnosis", r["diagnosis"])
        if method == "combined":
            data = archive.read("stage3_walker", run)["data"]
            for name in ("initial", "before_reread"):
                attach(name, data[name])
        if r.get("repair"):
            attach("repair", r["repair"], "repair", opt)
    status = (
        "BLOCKED"
        if r["stages"]["repair"]["status"] == "BLOCKED"
        else r["attempt_status"]
    )
    return dict(
        study="test",
        arm=arm,
        method=method,
        family=family,
        variant=variant,
        case_id=case.case_id,
        status=status,
        input=case.model_dump(mode="json"),
        pool=pool,
        config=asdict(CFG),
        attempt={k: v for k, v in r.items() if k != "calls"},
        calls=calls,
        validator=dict(replayed=True, error=error),
        commits=archive.events,
        judge=judged,
    )


async def frozen():
    check(sha(score.TRACK2.read_bytes()) == score.FROZEN[score.TRACK2], "Track2 drift")
    with ZipFile(score.TRACK2) as z:
        grades = judge_table(z)
        cases = {
            r["case_id"]: BlindCase.model_validate(r)
            for split in ["test", "probes"]
            for r in lines(z.read(f"step2/preview_{split}/blind/cases.jsonl"))
        }
        pools = {
            p["case_id"]: p
            for p in lines(z.read("step2/preview_test/postseal/pools.jsonl"))
        }
        fs = sorted(
            json.loads(z.read("step2/preview_test/owner/key.json")),
            key=lambda f: f["qid"],
        )
        idx = {
            cid: (i, v) for i, f in enumerate(fs, 1) for v, cid in f["case_ids"].items()
        }
        rows = []
        for db in sorted(p for p in z.namelist() if p.endswith("/cache.db")):
            archive = Archive(z.read(db))
            arm = db.split("/")[-2]
            for p in sorted(
                n
                for n in z.namelist()
                if n.startswith(db[:-8] + "attempts/") and n.endswith(".json")
            ):
                r = json.loads(z.read(p))
                cid = r["case_id"]
                pool = pools[cid] if r["repair_mode"] != "none" else None
                row = await frozen_row(
                    r,
                    arm,
                    cases[cid],
                    pool,
                    archive,
                    grades,
                    *idx.get(cid, (None, "probe")),
                )
                row["source"] = p
                rows.append(row)
    check(
        len(rows) == 390
        and {g["key"] for r in rows for g in r["judge"].values()} == set(grades),
        "unlinked judge keys",
    )
    return sorted(rows, key=lambda r: r["attempt"]["started_at_ns"])


class JournalReplay:
    def __init__(self, path, cfg, rec, override):
        db = path / "cache.db"
        check(not any(path.glob("cache.db-*")), "uncheckpointed Dev slot")
        self.ledger = Archive(db.read_bytes())
        self.ledger.events = []
        self.config, self.rec, self.override = cfg, rec, override
        self.calls = []

    async def ask(self, stage, instruction, payload):
        instruction = self.override or instruction
        h = digest([asdict(self.config), stage, instruction, payload])
        rec = self.rec
        check(h == rec["request"] and stage == rec["stage"], "dev request mismatch")
        c = dict(
            **rec,
            reconstructed=dict(instruction=instruction, payload=payload),
            text=None,
        )
        self.calls.append(c)
        if rec["wire_key"]:
            replay = Capture(self.ledger)
            replay.config = self.config
            c["text"] = "".join(
                [t async for t in replay.chunks(stage, instruction, payload)]
            )
            check(
                replay.calls[0]["key"] == rec["wire_key"]
                and replay.calls[0]["usage"] == rec["usage"],
                "dev cache mismatch",
            )
            if not rec["error"]:
                check(json.loads(c["text"]) == rec["value"], "dev response drift")
        if rec["error"]:
            raise ValueError(rec["error"])
        return rec["value"]


async def dev_row(
    study, r, case, path, incidents, *, gap=None, override=None, parent=None
):
    stage = r.get("stage", "structured")
    receipt = path / "calls" / f"00-{stage}.json"
    raw = receipt.read_bytes()
    rec = json.loads(raw)
    reused = r.get("reused", False)
    check(
        rec["request"] == r["request"]
        and rec["usage"]["total_tokens"] == r.get("policy_tokens", r["tokens"]),
        "dev record mismatch",
    )
    if override:
        check(
            r["cache_hit"] == rec["local_cache_hit"]
            and r["server"] == rec["server_model"]
            and r["fingerprint"] == rec["fingerprint"],
            "slot metadata drift",
        )
        check(
            sha(raw) == r["receipt"]
            and rec["value"] == r["raw"]
            and rec["usage"] == r["usage"]
            and rec["finished_ns"] - rec["started_ns"] == r["elapsed_ns"],
            "slot drift",
        )
    model = JournalReplay(path, dev.sv.MODELS[r["model"]], rec, override)
    client = model if override else dev.Request(model, "V" if reused else r["arm"], gap)
    out = err = kind = None
    try:
        out = await dev.invoke(client, stage, case)
    except ValueError as exc:
        err, kind = str(exc), type(exc).__name__
    check(
        len(model.calls) == 1
        and out == r["diagnosis"]
        and r["error"]
        == ((err.splitlines()[0] if err else None) if override else kind),
        "validator mismatch",
    )
    check(r["action"] == (out["decision"] if out else "ERROR"), "action drift")
    model.calls[0]["incremental_nano_usd"] = (
        0 if reused or rec["local_cache_hit"] else cost(rec["usage"], r["model"])
    )
    return dict(
        study=study,
        source=str(receipt.relative_to(ROOT)),
        arm=r["arm"],
        method=stage,
        family=r["family"],
        variant=r["variant"],
        case_id=case.case_id,
        status="ERROR" if err else "VALID",
        input=case.model_dump(mode="json"),
        config=asdict(model.config),
        attempt=r,
        calls=model.calls,
        commits=model.ledger.events,
        validator=dict(replayed=True, error=err),
        judge={},
        review_status="not_scored_here",
        prior_gap_source=parent,
        incidents=incidents,
        reused=reused,
    )


async def repair_dev(study):
    check(dev.identity() == DEV, "historical protocol drift")
    base = ROOT / "runs/structured_repair_dev" / DEV
    incident = read(base / "recovery_01/baseline.json")["incident"]
    cases = {(i, v, s): c for i, v, s, c, *_ in dev.source(study)}
    records = lines((base / study / "records.jsonl").read_bytes())
    rows = []
    gaps = {}
    for r in records:
        i, v, s, m, rep, a = [
            r[k] for k in ("family", "variant", "stage", "model", "rep", "arm")
        ]
        case = cases[i, v, s]
        check(digest(case) == r["case_sha"], "dev case drift")
        path = (
            base
            / study
            / m
            / f"round-{rep}"
            / str(i)
            / s
            / v
            / ("V" if r["reused"] else a)
        )
        gap = parent = None
        if a == "G":
            gap, parent = gaps[i, m, rep]
            check(bool(gap) == r["gap_supplied"] == (not r["reused"]), "gap routing")
        incidents = []
        if path / "calls" / f"00-{s}.pending" == base / incident["marker"]:
            check(incident["request"] == r["request"], "incident mismatch")
            incidents = [incident]
        row = await dev_row(study, r, case, path, incidents, gap=gap, parent=parent)
        if study == "e13" and s == "structured":
            detail = (r["diagnosis"] or {}).get("gap_detail")
            gaps[i, m, rep] = (
                detail["missing_relation"] if detail else None,
                row["source"],
            )
        rows.append(row)
    check(
        len(rows) == dev.NUM[study]
        and len({r["source"] for r in rows}) == {"e10": 288, "e13": 320}[study],
        "incomplete dev",
    )
    return rows


async def mechanisms(study):
    root = ROOT / "runs/structured_mechanisms_dev" / study
    if not (root / "manifest.json").exists():
        return [], {"snapshot": "no manifest"}
    m = read(root / "manifest.json")
    meta = m["meta"]
    check(
        m["protocol"] == digest(meta) == PROTOCOL[study]
        and meta["study"] == study
        and meta["schedule"] == digest(m["jobs"])
        and meta["inputs"] == digest(m["inputs"])
        and meta["prompts"] == {k: digest(p) for k, p in m["prompts"].items()},
        "manifest drift",
    )
    # Take a list once. Never connect to the live budget or read an uncommitted slot.
    complete = (root / "summary.json").is_file()
    results = sorted((root / "slots").glob("*/result.json"))
    rows = []
    for p in results:
        r = read(p)
        i = r["ordinal"]
        job = m["jobs"][i]
        check(
            p.parent.name == f"{i:04}" and all(r[k] == v for k, v in job.items()),
            "job drift",
        )
        visible = m["inputs"][r["index"]]["visible"]
        check(digest(visible) == r["payload"], "payload drift")
        case = BlindCase(case_id=digest(visible)[:18], **visible)
        incidents = [
            read(p.parent / str(j) / "incident.json") for j in range(1, r["physical"])
        ]
        check(
            1 <= r["physical"] <= 3
            and all(e["request"] == r["request"] for e in incidents)
            and sum(e["held"] for e in incidents) == r["held_nano"]
            and r["cost_nano"] == cost(r["usage"], r["model"]),
            "incident or accounting mismatch",
        )
        rows.append(
            await dev_row(
                study,
                r,
                case,
                p.parent / str(r["physical"]),
                incidents,
                override=m["prompts"][r["arm"]],
            )
        )
    check(not complete or len(results) == len(m["jobs"]), "summary with missing slots")
    if complete:
        summary = read(root / "summary.json")
        check(
            summary["rows_sha"] == digest([row["attempt"] for row in rows])
            and summary["protocol"] == m["protocol"]
            and summary["logical"] == len(rows)
            and summary["physical"] == sum(row["attempt"]["physical"] for row in rows),
            "closed study summary mismatch",
        )
    return rows, dict(
        protocol=m["protocol"],
        planned=len(m["jobs"]),
        snapshot="summary present" if complete else "partial / not accepted",
        unassessed=len(m["jobs"]) - len(results),
    )


def link_sources(rows):
    owners = {}
    for row in rows:
        for c in row["calls"]:
            if not c["cached"]:
                check(c["key"] not in owners, "ambiguous generation")
                owners[c["key"]] = row["source"]
    for row in rows:
        for c in row["calls"]:
            c["generation_source"] = owners[c["key"]]
            c["incremental_nano_usd"] = 0 if c["cached"] else cost(c["usage"], "pro")
    return rows


def budget(rows):
    amounts = {}
    with ZipFile(score.TRACK2) as z:
        for probe, name in [(False, "budget"), (True, "probes_budget")]:
            db = memory(z.read("runs/frozen_test_v4pro/" + name + ".sqlite3"))
            try:
                recorded = Counter(
                    v for (v,) in db.execute("select amount from reservations")
                )
            finally:
                db.close()
            usage = [
                c["usage"]
                for r in rows
                if r["arm"].startswith("probes") == probe
                for c in r["calls"]
                if not c["cached"]
            ]
            check(Counter(cost(u, "pro") for u in usage) == recorded, "budget mismatch")
            amounts[name] = dict(
                reservations=len(usage), nano_usd=sum(recorded.elements())
            )
    return amounts


def cost(usage, model):
    a, b, _ = dev.sv.PRICES[dev.sv.MODELS[model].model]
    return usage["prompt_tokens"] * a + usage["completion_tokens"] * b


def failure_layer(row):
    if row["status"] == "BLOCKED":
        return "dependency_blocked"
    error = row["validator"]["error"]
    if not error:
        return "valid"
    if row["attempt"].get("error_type") == "JSONDecodeError":
        return "json_decode"
    for c in row["calls"]:
        if c.get("error") and c.get("text") is not None:
            try:
                json.loads(c["text"])
            except json.JSONDecodeError:
                return "json_decode"
    if error == "open required checklist item":
        return "open_checklist_gate"
    if error == "new abstention requires a three-part gap_detail":
        return "missing_gap_detail"
    if "validation error" in error.splitlines()[0]:
        return "schema_or_model_validator"
    if error == "invalid leaf or ungrounded quotation":
        return "leaf_or_quotation"
    return "other_recorded_error"


def summarize(study, rows, meta):
    if not rows:
        return dict(**meta, positions=0)
    calls = [c for r in rows for c in r["calls"]]
    fresh = [
        c
        for r in rows
        if not r.get("reused")
        for c in r["calls"]
        if not c.get("cached", c.get("local_cache_hit"))
    ]
    incidents = [e for r in rows for e in r.get("incidents", [])]
    out = dict(
        **meta,
        positions=len(rows),
        statuses=Counter(r["status"] for r in rows),
        execution_outcomes=Counter(failure_layer(r) for r in rows),
        arms={
            arm: Counter(r["status"] for r in rows if r["arm"] == arm)
            for arm in sorted(set(r["arm"] for r in rows))
        },
        position_call_links=len(calls),
        positions_with_checklist=sum(bool(r.get("checklist")) for r in rows),
        generation_links_by_stage={
            s: dict(
                links=sum(c["stage"] == s for c in calls),
                fresh=sum(c["stage"] == s for c in fresh),
            )
            for s in sorted({c["stage"] for c in calls})
        },
        logged_generations=len(fresh),
        policy_reuses=sum(r.get("reused", False) for r in rows),
        local_cache_hits=sum(
            c.get("cached", c.get("local_cache_hit", False)) for c in calls
        ),
        generation_tokens=sum(c["usage"]["total_tokens"] for c in fresh),
        raw_text_links=sum(c["text"] is not None for c in calls),
        validator_outcomes_reproduced=sum(r["validator"]["replayed"] for r in rows),
        commits=Counter(e["stage"] for r in rows for e in r["commits"]),
        incident_count_on_completed_rows=len(incidents),
    )
    if study == "test":
        grades = {g["key"]: g for r in rows for g in r["judge"].values()}
        attempts = {
            g["body_sha"]: g["attempt"] for g in grades.values() if g["attempt"]
        }
        out.update(
            budget=budget(rows),
            track2=score.FROZEN[score.TRACK2],
            judge_archive=SEALED,
            judge=dict(
                logical=len(grades),
                semantic=sum(bool(g["body_sha"]) for g in grades.values()),
                deterministic=sum(not g["body_sha"] for g in grades.values()),
                requests=len(attempts),
                nano_usd=sum(a["cost"] for a in attempts.values()),
                tokens=sum(
                    a["receipt"]["metadata"]["usage"]["total_tokens"]
                    for a in attempts.values()
                ),
                gate="DEV_NO_GO / CAL-07 owner exception",
            ),
            retrieval=retrieval.summarize(rows),
        )
    else:
        out.update(
            protocol=PROTOCOL.get(study, DEV),
            settled_completed_nano_usd=sum(
                cost(c["usage"], r["attempt"]["model"])
                for r in rows
                if not r["reused"]
                for c in r["calls"]
                if not c["local_cache_hit"]
            ),
            held_completed_nano_usd=sum(e["held"] for e in incidents),
        )
    return out


def compact(r):
    a = r["attempt"]
    key = "attempt" if r["study"] == "test" else "ordinal"
    d = {
        k: r[k]
        for k in (
            "study",
            "family",
            "variant",
            "arm",
            "method",
            "case_id",
            "status",
            "source",
        )
    }
    d.update(
        id=a.get(key),
        model=a.get("model", r["config"]["model"]),
        rep=a.get("rep"),
        reused=r.get("reused", False),
        question=r["input"]["question"],
        checklist=r.get("checklist"),
        repair_mode=a.get("repair_mode"),
        diagnosis=a.get("diagnosis"),
        selected=a.get("selection", a.get("oracle_option_id")),
        repair=a.get("repair"),
        calls=[
            dict(
                stage=c["stage"],
                cached=c.get("cached", c.get("local_cache_hit")),
                tokens=c["usage"]["total_tokens"],
                incremental_nano_usd=c["incremental_nano_usd"],
                generation_s=c.get("elapsed_s") if not c.get("cached") else None,
                receipt_s=(c["finished_ns"] - c["started_ns"]) / 1e9
                if "finished_ns" in c and not r.get("reused")
                else None,
            )
            for c in r["calls"]
        ],
        validator=r["validator"],
        execution_outcome=failure_layer(r),
        error_stage=a.get("error_stage"),
        incidents=r.get("incidents", []),
        judge={
            k: dict(key=g["key"], body=g["body_sha"], rating=g["rating"])
            for k, g in r["judge"].items()
        },
    )
    return d


async def load(study):
    if study == "test":
        rows, meta = link_sources(await frozen()), {}
    elif study in ("e10", "e13"):
        rows, meta = await repair_dev(study), {}
    else:
        rows, meta = await mechanisms(study)
    for row in rows:
        for c in row["calls"]:
            if c["stage"] == "structured" and c["text"]:
                try:
                    raw = json.loads(c["text"])
                except json.JSONDecodeError:
                    raw = None
                row["checklist"] = (
                    raw.get("requirements") if isinstance(raw, dict) else None
                )
    return rows, meta


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    studies = ["test", "e10", "e13", "e12", "e11"]
    parser.add_argument("--study", choices=["all", *studies], default="all")
    parser.add_argument(
        "--view", choices=["summary", "compact", "full", "retrieval"], default="summary"
    )
    for f in [
        "arm",
        "method",
        "case_id",
        "family",
        "variant",
        "model",
        "rep",
        "status",
        "repair_mode",
    ]:
        parser.add_argument("--" + f.replace("_", "-"))
    args = vars(parser.parse_args())
    study, view = args.pop("study"), args.pop("view")
    filters = {k: v for k, v in args.items() if v is not None}
    if view == "summary" and filters:
        parser.error("Use --view compact or full with filters")
    if view == "retrieval" and study not in ("all", "test"):
        parser.error("Test only")
    if view == "retrieval":
        study = "test"
    report = {}
    total = 0
    for name in studies if study == "all" else [study]:
        rows, meta = await load(name)
        if view == "summary":
            report[name] = summarize(name, rows, meta)
            continue
        matched = [
            r
            for r in rows
            if all(
                str(
                    r.get(
                        k,
                        r["attempt"].get(
                            k, r["config"]["model"] if k == "model" else None
                        ),
                    )
                )
                == v
                for k, v in filters.items()
            )
        ]
        if view == "retrieval":
            matched = list(retrieval.cases(matched))
        for row in matched:
            total += 1
            print(
                json.dumps(
                    compact(row) if view == "compact" else row, ensure_ascii=False
                )
            )
    if view == "summary":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif not total:
        parser.error("No matching completed rows")


if __package__:
    from . import retrieval
else:
    import retrieval
if __name__ == "__main__":
    check(__debug__, "Do not use -O")
    asyncio.run(main())
