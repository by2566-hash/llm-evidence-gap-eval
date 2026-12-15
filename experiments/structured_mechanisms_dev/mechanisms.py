"""One Structured diagnosis. Offline by default. No live path for E12-R."""

import argparse
import asyncio
import fcntl
import json
import os
import random
import sys
from pathlib import Path
from collections import Counter
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256

from panels import panel

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "structured_repair_dev"
sys.path.insert(0, str(DEV))
import resume_dev as recovery  # noqa: E402
from src.contracts import BlindCase, canonical, digest  # noqa: E402
import mechanism_scores as scoring  # noqa: E402

dev = recovery.dev
sv = dev.sv
CAP = {"e12": 1500000000, "e11": 2000000000}
N = {"e12": 384, "e11": 576}
RULES = {
    "e12": "Distinguish a condition ruled out by the evidence from one still unknown, and check whether any equivalent supported path already determines the answer.",
    "e11": "For each cited premise, check that the cited text supports the required subject, attribute, relation direction, time and scope.",
}
SEED = {"e12": 461221, "e11": 461121}
BASE = sv.ROOT / "runs/structured_mechanisms_dev"
require = recovery.require


def read(path):
    return json.loads(path.read_bytes())


def fixed(path, obj):
    data = canonical(obj)
    if path.exists():
        require(path.read_text() == data, f"Artifact mismatch: {path}")
    else:
        sv.write(path, data)


def edit(instruction, study, arm):
    require(
        sha256(instruction.encode()).hexdigest()
        == dev.ORDER["structured"]["baseline_sha256"],
        "Baseline drift",
    )
    if arm == "A":
        return instruction
    assert arm == "B"
    marker = " On ABSTAIN fill gap_detail:"
    assert instruction.count(marker) == 1
    changed = instruction.replace(marker, " " + RULES[study] + marker)
    assert changed.replace(" " + RULES[study], "") == instruction
    assert changed.split(dev.RULE)[1] == instruction.split(dev.RULE)[1]
    return changed


def case_for(item):
    return BlindCase(case_id=digest(item["visible"])[:18], **item["visible"])


class Captured(Exception):
    pass


async def prompt():
    class Probe:
        ledger = None
        calls = []
        config = sv.MODELS["pro"]

        async def ask(self, stage, instruction, payload):
            assert stage == "structured"
            raise Captured(instruction)

    try:
        await dev.invoke(Probe(), "structured", case_for(next(panel("e12"))))
    except Captured as exc:
        return exc.args[0]
    raise RuntimeError("Could not capture prompt")


def schedule(study, items):
    rng = random.Random(SEED[study])
    for rep in sv.ROUNDS:
        blocks = [(model, i) for i in range(len(items)) for model in sv.MODELS]
        rng.shuffle(blocks)
        # Each model and stratum has equal A-first / B-first counts in each round.
        order = {}
        for m in sv.MODELS:
            for v in sorted({it["variant"] for it in items}):
                ids = [i for i, it in enumerate(items) if it["variant"] == v]
                rng.shuffle(ids)
                for j, i in enumerate(ids):
                    order[m, i] = "AB" if j % 2 == 0 else "BA"
        for m, i in blocks:
            item = items[i]
            for arm in order[m, i]:
                yield dict(
                    model=m,
                    rep=rep,
                    index=i,
                    arm=arm,
                    family=item["family"],
                    variant=item["variant"],
                    axis=item["axis"],
                    payload=digest(item["visible"]),
                )


async def plan(study):
    require(
        __debug__ and dev.identity() == recovery.KEY,
        "Upstream protocol drift or assertions disabled",
    )
    assert "> " + RULES[study] in (DEV / (study.upper() + "_DESIGN.md")).read_text()
    items = list(panel(study))
    base = await prompt()
    prompts = {a: edit(base, study, a) for a in "AB"}
    jobs = list(schedule(study, items))
    assert len(jobs) == N[study] and len(items) * 12 == len(jobs)
    assert len({digest(x["visible"]) for x in items}) == len(items)
    for i, j in enumerate(jobs):
        item = items[j["index"]]
        cfg = sv.MODELS[j["model"]]
        instruction = prompts[j["arm"]]
        assert item["visible"] == case_for(item).visible()
        j["request"] = digest([asdict(cfg), "structured", instruction, item["visible"]])
        assert (
            len(instruction.encode()) + len(canonical(item["visible"]).encode()) + 4096
            < sv.BOUND
        )
        if i % 2:
            prev = jobs[i - 1]
            assert all(j[k] == prev[k] for k in ("model", "index", "payload", "rep"))
            assert j["arm"] != prev["arm"] and j["request"] != prev["request"]
    assert set(Counter(j["request"] for j in jobs).values()) == {3}
    meta = dict(
        study=study,
        upstream=dev.identity(),
        seed=SEED[study],
        prices=sv.PRICES,
        cap=CAP[study],
        inputs=digest(items),
        schedule=digest(jobs),
        prompts={a: digest(x) for a, x in prompts.items()},
        files={
            p.name: recovery.sha(p)
            for p in [
                HERE / "mechanisms.py",
                HERE / "panels.py",
                HERE / "mechanism_scores.py",
                HERE / "PROTOCOL.md",
                DEV / "resume_dev.py",
                DEV / (study.upper() + "_DESIGN.md"),
                DEV / "e12_review_20261212/E12_MECHANISMS.md",
            ]
        },
    )
    return items, jobs, prompts, meta


class Client:
    def __init__(self, study, job, ledger, transport, path):
        self.job, self.study, self.ledger = job, study, ledger
        self.inner = sv.Journal(ledger, sv.MODELS[job["model"]], transport, path)
        self.config, self.calls = self.inner.config, self.inner.calls

    async def ask(self, stage, instruction, payload):
        assert (
            stage == "structured"
            and not self.calls
            and digest(payload) == self.job["payload"]
        )
        instruction = edit(instruction, self.study, self.job["arm"])
        assert (
            digest([asdict(self.config), stage, instruction, payload])
            == self.job["request"]
        )
        return await self.inner.ask(stage, instruction, payload)


def ceiling(model):
    c = sv.MODELS[model]
    a, b, bound = sv.PRICES[c.model]
    return a * bound + b * c.max_tokens


class Buffered:
    def __init__(self, meter):
        self.meter = meter

    async def stream(self, cfg, body):
        packets = [p async for p in self.meter.stream(cfg, body)]
        for p in packets:
            yield p


async def position(root, study, j, idx, item, meter, charges, sleep):
    slot = root / "slots" / f"{idx:04}"
    for attempt in range(3):
        path = slot / str(attempt + 1)
        calls = path / "calls"
        pending = calls / "00-structured.pending"
        receipt = calls / "00-structured.json"
        incident = path / "incident.json"
        if incident.exists():
            e = read(incident)
            require(
                not receipt.exists()
                and pending.read_text() == j["request"] == e["request"]
                and e["row"] == len(charges) + 1
                and e["held"] == ceiling(j["model"]),
                "Incident mismatch",
            )
            charges.append(e["held"])
            require(
                e["retryable"] and attempt < 2,
                "Unresolved transport incident or retry limit",
            )
            continue
        existing = receipt.exists()
        require(not pending.exists(), "Interrupted request, inspect before continuing")
        if not existing:
            require(meter is not None, "Incomplete run, no live permission")
            require(
                not (slot / "result.json").exists()
                and not (root / "summary.json").exists(),
                "Missing original receipt, stop",
            )
            require(
                len(charges) >= meter.initial
                and recovery.reservations(root) == list(enumerate(charges, 1)),
                "Ledger mismatch before dispatch",
            )
            if attempt:
                await sleep(2**attempt)
        ledger = sv.Ledger(path)
        if not existing:
            require(
                not recovery.sql(ledger.db, "SELECT key FROM cache"),
                "Unmatched cached reply",
            )
            meter.row = None
        client = Client(study, j, ledger, Buffered(meter) if meter else None, calls)
        diagnosis = err = None
        try:
            try:
                diagnosis = await dev.invoke(client, "structured", case_for(item))
            except ValueError as exc:
                if len(client.calls) != 1:
                    raise
                err = str(exc).splitlines()[0]
        except Exception as exc:
            if (
                not existing
                and meter.row is not None
                and pending.exists()
                and not receipt.exists()
            ):
                if recovery.sql(ledger.db, "SELECT key FROM cache"):
                    raise
                if recovery.reservations(root)[-1] != (meter.row, ceiling(j["model"])):
                    raise
                fixed(
                    incident,
                    dict(
                        row=meter.row,
                        held=ceiling(j["model"]),
                        request=j["request"],
                        retryable=recovery.transient(exc),
                        kind=type(exc).__name__,
                    ),
                )
                charges.append(ceiling(j["model"]))
                if recovery.transient(exc) and attempt < 2:
                    continue
            raise
        require(len(client.calls) == 1 and receipt.is_file(), "Missing logical receipt")
        rec = read(receipt)
        assert rec["request"] == j["request"] and rec["stage"] == "structured"
        settled = recovery.amount(rec, j["model"])
        charges.append(settled)
        if rec["wire_key"]:
            cache = ledger.cached(rec["wire_key"])
            require(cache and cache["meta"]["usage"] == rec["usage"], "Cache mismatch")
            if not rec["error"]:
                assert json.loads(cache["text"]) == rec["value"]
        raw = rec["value"]
        row = dict(
            **j,
            ordinal=idx,
            action=diagnosis["decision"] if diagnosis else "ERROR",
            error=err,
            raw=raw,
            diagnosis=diagnosis,
            receipt=recovery.sha(receipt),
            usage=rec["usage"],
            tokens=rec["usage"]["total_tokens"],
            physical=attempt + 1,
            cache_hit=rec["local_cache_hit"],
            server=rec["server_model"],
            fingerprint=rec["fingerprint"],
            cost_nano=settled,
            held_nano=ceiling(j["model"]) * attempt,
            elapsed_ns=rec["finished_ns"] - rec["started_ns"],
        )
        fixed(slot / "result.json", row)
        return row
    raise RuntimeError("Retry limit")


async def execute(root, study, bundle, network=None, sleep=asyncio.sleep, cap=None):
    items, jobs, prompts, meta = bundle
    cap = CAP[study] if cap is None else cap
    require(cap <= CAP[study] and cap > 0, "Cap violation")
    if network is None:
        require((root / "summary.json").is_file(), "No completed study to audit")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "manifest.json").exists():
            require(
                network is not None
                and not any(p.name != "lock" for p in root.iterdir()),
                "Missing manifest",
            )
        fixed(
            root / "manifest.json",
            dict(
                protocol=digest(meta),
                meta=meta,
                cap=cap,
                jobs=jobs,
                inputs=items,
                prompts=prompts,
            ),
        )
        db = root / "budget.sqlite3"
        prior = recovery.reservations(root) if db.exists() else []
        require(
            len(prior)
            == sum(1 for p in root.glob("slots/*/*/calls/00-structured.json"))
            + sum(1 for p in root.glob("slots/*/*/incident.json")),
            "Unmatched reservation or missing receipt",
        )
        for p in root.glob("slots/*/*/calls/*.pending"):
            require(
                (p.parent.parent / "incident.json").exists(),
                "Unreconciled interruption",
            )
        meters = {}
        if network is not None:
            for m, cfg in sv.MODELS.items():
                mt = recovery.Meter(
                    db,
                    sv.CompleteStream(network),
                    pricing=sv.PRICES,
                    cap_nanodollars=cap,
                    expected_config=cfg,
                    max_concurrency=1,
                )
                mt.initial = len(prior)
                meters[m] = mt
        charges = []
        rows = []
        fingerprint = {}
        for idx, j in enumerate(jobs):
            start = len(charges)
            row = await position(
                root,
                study,
                j,
                idx,
                items[j["index"]],
                meters.get(j["model"]),
                charges,
                sleep,
            )
            for k in range(start, min(len(charges), len(prior))):
                require(prior[k] == (k + 1, charges[k]), "Prior ledger mismatch")
            if (
                fingerprint.setdefault(j["model"], row["fingerprint"])
                != row["fingerprint"]
            ):
                raise RuntimeError(
                    "Server fingerprint changed. Retain receipts for audit"
                )
            rows.append(row)
            if len(rows) % 48 == 0 and network is not None:
                print(
                    f"{study} {len(rows)}/{len(jobs)} exposure incl holds ${sum(charges) / 1e9:.6f}",
                    flush=True,
                )
        assert (
            recovery.reservations(root) == list(enumerate(charges, 1))
            and sum(charges) <= cap
        )
        per_arm = {}
        for name in sv.MODELS:
            for arm in "AB":
                group = [r for r in rows if r["model"] == name and r["arm"] == arm]
                per_arm[name + arm] = dict(
                    logical=len(group),
                    physical=sum(r["physical"] for r in group),
                    actions=dict(Counter(r["action"] for r in group)),
                    errors=dict(Counter(r["error"] for r in group if r["error"])),
                    usage={
                        k: sum(r["usage"].get(k, 0) or 0 for r in group)
                        for k in (
                            "total_tokens",
                            "prompt_tokens",
                            "completion_tokens",
                            "prompt_cache_hit_tokens",
                            "prompt_cache_miss_tokens",
                        )
                    },
                    cost_usd=sum(r["cost_nano"] for r in group) / 1e9,
                    held_usd=sum(r["held_nano"] for r in group) / 1e9,
                )
        summary = dict(
            protocol=digest(meta),
            logical=len(rows),
            physical=len(charges),
            cached=sum(r["cache_hit"] for r in rows),
            tokens=sum(r["tokens"] for r in rows),
            cost_usd=sum(r["cost_nano"] for r in rows) / 1e9,
            held_usd=sum(r["held_nano"] for r in rows) / 1e9,
            exposure_usd=sum(charges) / 1e9,
            rows_sha=digest(rows),
            fingerprints=fingerprint,
            by_model_arm=per_arm,
        )
        fixed(root / "summary.json", summary)
        scoring.export(root, items, rows)
        return rows, summary


async def main(args):
    s = args.study
    bundle = await plan(s)
    items, jobs, prompts, meta = bundle
    key = digest(meta)
    assert key == (HERE / (s + ".sha256")).read_text().strip(), (
        "Plan changed. Do not run."
    )
    root = BASE / s
    mode = "offline"
    report = dict(
        study=s,
        protocol=key,
        families=len(items) // 4,
        inputs=len(items),
        logical=len(jobs),
        cap_usd=CAP[s] / 1e9,
        scheduled_by_model=dict(Counter(r["model"] for r in jobs)),
        hold_usd={k: ceiling(k) / 1e9 for k in sv.MODELS},
        output=str(root),
    )
    if args.live:
        require(args.max_usd == Decimal(CAP[s]) / 10**9, "Use exact study ceiling")
        require(
            args.reviewed == key,
            "Confirm both independent content checks on this input version",
        )
        sv.load_dotenv(sv.ROOT / ".env")
        require(bool(os.environ.get("DEEPSEEK_API_KEY")), "Missing DEEPSEEK_API_KEY")
        mode = "live"
        _, report["results"] = await execute(root, s, bundle, sv.HTTPTransport())
    elif args.audit or args.ratings:
        mode = "audit"
        rows, report["results"] = await execute(root, s, bundle)
        if args.ratings:
            mapping = read(root / "owner_map.json")
            grades = scoring.labels(args.ratings, mapping)
            incomplete = scoring.unresolved(items, rows, grades)
            if incomplete:
                print(json.dumps(incomplete, indent=2))
                raise SystemExit("Incomplete review, no final decision")
            result = scoring.summarize(items, rows, grades)
            result.update(
                protocol=key,
                ratings_sha=recovery.sha(args.ratings),
                rows_sha=digest(rows),
            )
            output = root / ("analysis-" + result["ratings_sha"] + ".json")
            fixed(output, result)
            report.update(analysis=str(output), decision=result["decision"])
    else:
        report.update(prompt_addition=RULES[s], existing_folder=root.exists())
    print(json.dumps(dict(mode=mode, **report), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=list(CAP))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--ratings", type=Path)
    parser.add_argument("--max-usd", type=Decimal)
    parser.add_argument(
        "--reviewed", help="Confirm content review of the given Dev protocol digest"
    )
    asyncio.run(main(parser.parse_args()))
