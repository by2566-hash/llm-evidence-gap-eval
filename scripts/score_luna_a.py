"""Frozen Test only. Default to offline preflight. An explicit --live and USD cap enable dispatch."""

import argparse
import asyncio
from collections import Counter
from contextlib import closing
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "private/track3_dev_repeat"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import repeat
from routing import route, instruction, assemble
from src.contracts import digest, canonical
from src.grading import prepare
from src.evaluation import read_jsonl
import frozen_rq as rq

LUNA = repeat.b
OUT = ROOT / "runs/test_luna_A_20261212"
TRACK2 = ROOT / "runs/track2_seal_20261210/track2_prejudge_20261210.zip"
TRACK3 = ROOT / "runs/track3_dev_seal_20261211/track3_dev_luna_A_20261211.zip"
REFERENCE = ROOT / "private/test_review_20261208/references.jsonl"
MAPPING = "410014f3f76ea746c516d3d5f5db4b0fbb04122780549b491265c1812d21c9e3"
RULE = repeat.trial.HERE / "A.txt"
IN_RATE, OUT_RATE, LIMIT = LUNA.PRICES[LUNA.NAME]
RESERVE = IN_RATE * LIMIT + OUT_RATE * LUNA.CONFIG.max_tokens
NANO = 1_000_000_000
FROZEN = {
    TRACK2: "9a7854530999fe4459a565042cad201f4877ba88ed609a42db7abbcffbe94e20",
    TRACK3: "079963a0356ef62f90422d08c586f747847339ea1b03cb60d4a5d2b63d23af2a",
    ROOT
    / "Track3_Closeout_20261212.md": "2d9245559a7b32e1fd5bd8b61ac587b79042fb89e7ca983ebf7efcf18d0e2190",
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    for path, expected in FROZEN.items():
        check(sha(path) == expected, f"Frozen input changed: {path.name}")
    for path, index in ((TRACK2, "seal/SHA256SUMS"), (TRACK3, "FILES.sha256")):
        with ZipFile(path) as archive:
            for line in archive.read(index).decode().splitlines():
                expected, name = line.split(None, 1)
                check(hashlib.sha256(archive.read(name)).hexdigest() == expected, name)
                # Verify every local dependency used for scoring and reporting.
                if name.startswith(("src/", "step2/", "private/", "scripts/", "runs/")):
                    check(sha(ROOT / name) == expected, f"Working copy differs: {name}")
    with ZipFile(TRACK2) as archive:
        return [
            json.loads(row)
            for row in archive.read("grading/test_rating_requests.jsonl").splitlines()
        ]


def request(material):
    case, candidate, reference = material
    schema = route(candidate, reference)
    if schema is None:
        return LUNA.request_for(
            material,
            dict(
                source="deterministic",
                fields=assemble(candidate, reference, None).model_dump(),
            ),
        )
    payload = {
        **case.visible(),
        "candidate": candidate.model_dump(mode="json"),
        "reference": reference.model_dump(mode="json", exclude={"span_quotes"}),
    }
    wire = LUNA.request_for(
        material,
        dict(
            instruction_sha256=digest(instruction(schema)),
            payload_sha256=digest(payload),
        ),
    )
    if candidate.decision == "ANSWER":
        wire = repeat.trial.amended(wire, RULE.read_text().strip())
    return wire


def replay_dev():
    jobs, panel, rows, materials, bodies, _ = repeat.prepare()
    archived = json.loads((repeat.OUT / "manifest.json").read_bytes())["requests"]
    check(
        len(jobs) == 30 and {k: request(m) for k, m in materials.items()} == bodies,
        "Dev request construction drift",
    )
    check(
        {k: digest(v) if v else None for k, v in bodies.items()} == archived,
        "Dev wire digest mismatch",
    )
    usage = []
    for row in rows:
        key = row["key"]
        receipt = None
        if bodies[key]:
            receipt = json.loads((repeat.OUT / "receipts" / f"{key}.json").read_bytes())
            usage.append(receipt["metadata"]["usage"])
        row["luna"] = LUNA.read_grade(materials[key], bodies[key], receipt)
    result = LUNA.report(rows, jobs, panel, repeat.e1.reviewer_labels())
    saved = json.loads((repeat.OUT / "comparison.json").read_bytes())
    check(
        all(
            result[k] == saved[k]
            for k in ("statistics", "outcome", "regressions", "strict_gap", "statuses")
        ),
        "Dev replay mismatch",
    )
    check(
        result["outcome"] == "DEV_NO_GO"
        and result["regressions"] == [["CAL-07", "gap_coverage", "disagreed"]]
        and len(usage) == 26,
        "Unexpected waiver scope",
    )
    return usage, result["statistics"]


def report_sources():
    return [
        Path(rq.__file__),
        ROOT / "paper/fill_macros.py",
        ROOT / "paper/macros.tex",
        ROOT / "paper/tables.tex",
    ]


def preflight():
    check(__debug__, "Run without -O to preserve validation")
    jobs = verify_inputs()
    usage, calibration = replay_dev()
    check(
        (LUNA.NAME, IN_RATE, OUT_RATE, LIMIT, RESERVE)
        == ("gpt-6-luna", 200, 500, 1050000, 212000000),
        "Unexpected Luna budget configuration",
    )
    refs = read_jsonl(REFERENCE)
    check(len(refs) == 96 and len(jobs) == 307, "Unexpected reference or job count")
    rq.verify_sources(jobs)
    materials = prepare(
        jobs,
        read_jsonl(ROOT / "step2/preview_test/blind/cases.jsonl"),
        read_jsonl(ROOT / "step2/preview_test/postseal/pools.jsonl"),
        refs,
    )
    mapping, bodies = {}, {}
    for key, material in sorted(materials.items()):
        body = request(material)
        mapping[key] = digest(body) if body else None
        if body:
            check(bodies.setdefault(mapping[key], body) == body, "Request collision")
        else:
            LUNA.read_grade(material, None, None)
    check(
        digest(mapping) == MAPPING and len(bodies) == 203, "Test key mapping mismatch"
    )
    dev_total = sum(
        IN_RATE * u["prompt_tokens"] + OUT_RATE * u["completion_tokens"] for u in usage
    )
    estimate = dev_total * len(bodies) / len(usage) / NANO
    manifest = dict(
        model=LUNA.NAME,
        reasoning_effort="medium",
        max_completion_tokens=4000,
        rates_nano=[IN_RATE, OUT_RATE],
        reserve_nano=RESERVE,
        mapping_sha256=MAPPING,
        inputs={p.name: h for p, h in FROZEN.items()},
        scorer_sha256=sha(Path(__file__)),
        report_sources={p.name: sha(p) for p in report_sources()},
        original_gate="DEV_NO_GO",
        owner_exception="CAL-07",
        draws=1000,
        seed=1011,
        logical_keys=len(mapping),
        rule_only=sum(v is None for v in mapping.values()),
        unique_bodies=len(bodies),
        max_test_cap_usd=1.00,
        reservation_usd=RESERVE / NANO,
        api_routes="A for answers, original Luna for abstentions",
        semantic_keys=sum(bool(v) for v in mapping.values()),
        max_body_bytes=max(len(canonical(v).encode()) for v in bodies.values()),
        dev_mean_projected_usd=round(estimate, 6),
        LICENSE_STATUS="UNKNOWN",
    )
    return manifest, materials, mapping, bodies, calibration


def open_ledger(db, manifest):
    with db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, manifest TEXT NOT NULL)"
        )
        db.execute("""CREATE TABLE IF NOT EXISTS attempts
                    (id INTEGER PRIMARY KEY, body TEXT NOT NULL, started_ns INTEGER NOT NULL,
                     cost INTEGER NOT NULL, status TEXT NOT NULL, receipt TEXT, checksum TEXT)""")
        db.execute("INSERT OR IGNORE INTO config VALUES (1,?)", (canonical(manifest),))
        check(
            db.execute("SELECT manifest FROM config WHERE id=1").fetchone()[0]
            == canonical(manifest),
            "Frozen run identity or cap differs",
        )
    check(
        db.execute("PRAGMA quick_check").fetchone() == ("ok",),
        "Ledger integrity check failed",
    )


def charge(receipt):
    usage = receipt["metadata"].get("usage") or {}
    p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
    check(
        type(p) is int
        and type(c) is int
        and 0 < p <= LIMIT
        and 0 < c <= LUNA.CONFIG.max_tokens
        and p + c == usage.get("total_tokens"),
        "Unverified provider usage",
    )
    return p * IN_RATE + c * OUT_RATE


def reserve(db, key, cap):
    with db:
        db.execute("BEGIN IMMEDIATE")
        spent = db.execute("SELECT COALESCE(SUM(cost),0) FROM attempts").fetchone()[0]
        check(
            spent + RESERVE <= cap, "Shared Test cap cannot cover another reservation"
        )
        return db.execute(
            "INSERT INTO attempts(body,started_ns,cost,status) VALUES(?,?,?,'pending')",
            (key, time.time_ns(), RESERVE),
        ).lastrowid


def replay(db, bodies):
    receipts, attempts = {}, Counter()
    for key, cost, status, raw, checksum in db.execute(
        "SELECT body,cost,status,receipt,checksum FROM attempts ORDER BY id"
    ):
        check(key in bodies and key not in receipts, "Unknown or repeated billed body")
        attempts[key] += 1
        check(attempts[key] <= 2, "Too many physical attempts")
        if status in ("pending", "interrupted"):
            check(cost == RESERVE, "Invalid retained reservation")
            continue
        receipt = json.loads(raw)
        check(
            status == "received"
            and digest(receipt) == checksum
            and receipt["request_sha256"] == key
            and charge(receipt) == cost,
            "Receipt or ledger mismatch",
        )
        receipts[key] = receipt
    return receipts, attempts


async def score(db, plan, cap, network, retry_interrupted=False):
    _, materials, mapping, bodies, _ = plan
    receipts, counts = replay(db, bodies)
    transport = LUNA.WireTransport(network)
    pending = set(counts) - set(receipts)
    check(
        not pending
        or (
            retry_interrupted and len(pending) == 1 and counts[next(iter(pending))] == 1
        ),
        "Uncertain attempt held in full. Inspect the ledger before an explicit --retry-interrupted.",
    )
    by_body = {}
    for key, wire in mapping.items():
        by_body.setdefault(wire, []).append(key)
    ratings = {}
    for wire, keys in by_body.items():
        receipt = receipts.get(wire)
        if wire and not receipt:
            row = reserve(db, wire, cap)
            try:
                receipt = await LUNA.collect(transport, bodies[wire])
            except BaseException as exc:
                with db:
                    db.execute(
                        "UPDATE attempts SET status='interrupted',receipt=? WHERE id=?",
                        (
                            canonical(
                                dict(
                                    error=type(exc).__name__,
                                    http_status=getattr(exc, "code", None),
                                )
                            ),
                            row,
                        ),
                    )
                raise
            # Persist every returned answer, including truncated or malformed completions.
            try:
                cost, status = charge(receipt), "received"
            except (RuntimeError, AttributeError, TypeError, KeyError):
                cost, status = RESERVE, "invalid_usage"
            with db:
                db.execute(
                    "UPDATE attempts SET status=?,cost=?,receipt=?,checksum=? WHERE id=?",
                    (status, cost, canonical(receipt), digest(receipt), row),
                )
            check(
                status == "received",
                "Invalid usage. Full reservation and response retained. Stop for audit.",
            )
            receipts[wire] = receipt
            if len(receipts) % 10 == 0 or len(receipts) == len(bodies):
                print(
                    f"Received {len(receipts)}/{len(bodies)} unique requests",
                    flush=True,
                )
        for key in keys:
            grade = LUNA.read_grade(materials[key], bodies.get(wire), receipt)
            check(
                grade["status"] == "valid",
                f"Invalid completion retained for {wire}. Inspect before proceeding.",
            )
            ratings[key] = grade["fields"]
    check(
        set(ratings) == set(mapping) and set(replay(db, bodies)[0]) == set(bodies),
        "Incomplete ratings",
    )
    return ratings


def publish(out, db, plan, ratings):
    manifest, _, mapping, _, calibration = plan
    db.row_factory = sqlite3.Row
    attempts = [dict(r) for r in db.execute("SELECT * FROM attempts ORDER BY id")]
    db.row_factory = None
    cost = sum(r["cost"] for r in attempts)
    check(cost <= manifest["cap_nano"], "Over budget")
    account = dict(
        attempts=len(attempts),
        received=sum(r["status"] == "received" for r in attempts),
        settled_usd=sum(r["cost"] for r in attempts if r["status"] == "received")
        / NANO,
        exposure_usd=cost / NANO,
        held_usd=sum(r["cost"] for r in attempts if r["status"] != "received") / NANO,
    )
    payloads = rq.render(ratings, calibration)
    payloads.update(
        {
            "manifest.json": canonical(manifest),
            "mapping.json": canonical(mapping),
            "accounting.json": canonical(account),
            "attempts.jsonl": "".join(canonical(r) + "\n" for r in attempts),
            "Track3_Closeout_20261212.md": (
                ROOT / "Track3_Closeout_20261212.md"
            ).read_text(),
        }
    )
    for path in [Path(__file__), *report_sources()]:
        check(
            sha(path)
            == (
                manifest["scorer_sha256"]
                if path == Path(__file__)
                else manifest["report_sources"][path.name]
            ),
            "Reporting code changed",
        )
        payloads["source/" + path.name] = path.read_text()
    target = out / "results.zip"
    checksums = "".join(
        f"{hashlib.sha256(v.encode()).hexdigest()}  {k}\n"
        for k, v in sorted(payloads.items())
    )
    payloads["SHA256SUMS"] = checksums
    if not target.exists():
        tmp = target.with_suffix(".tmp")
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for name, content in payloads.items():
                z.writestr(name, content)
        with ZipFile(tmp) as z:
            check(
                z.testzip() is None
                and all(z.read(k) == v.encode() for k, v in payloads.items()),
                "ZIP mismatch",
            )
        tmp.replace(target)
    with ZipFile(target) as z:
        check(
            len(z.namelist()) == len(payloads)
            and all(z.read(k) == v.encode() for k, v in payloads.items()),
            "Existing result archive differs",
        )
    payloads["results.zip.sha256"] = sha(target) + "  results.zip\n"
    (out / "source").mkdir(exist_ok=True)
    for name, content in payloads.items():
        path = out / name
        if path.exists():
            check(path.read_bytes() == content.encode(), f"Output drift: {name}")
        else:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)
    print(
        json.dumps(dict(**account, archive=str(target), sha256=sha(target)), indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-usd", type=Decimal)
    parser.add_argument("--retry-interrupted", action="store_true")
    args = parser.parse_args()
    if args.live != (args.max_usd is not None) or (
        args.retry_interrupted and not args.live
    ):
        parser.error("Use --live with --max-usd to dispatch requests")
    if args.live and not (
        args.max_usd.is_finite() and Decimal("0.212") <= args.max_usd <= 1
    ):
        parser.error("Test ceiling must be between $0.212 and $1.00")
    plan = preflight()
    manifest = plan[0]
    print(json.dumps(manifest, indent=2), flush=True)
    if not args.live:
        if (OUT / "budget.sqlite3").exists():
            with closing(
                sqlite3.connect(
                    (OUT / "budget.sqlite3").as_uri() + "?mode=ro", uri=True
                )
            ) as db:
                received, counts = replay(db, plan[3])
                print(
                    "Receipts",
                    len(received),
                    "unresolved",
                    len(set(counts) - set(received)),
                )
        return
    LUNA.load_dotenv(ROOT / ".env")
    check(os.getenv(LUNA.CONFIG.key_env), "Missing local OpenAI credential")
    manifest["cap_nano"] = int(args.max_usd * NANO)
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = OUT / "budget.sqlite3"
        established = any(
            p.name not in ("budget.sqlite3", "run.lock") for p in OUT.iterdir()
        )
        check(
            not established or (ledger.exists() and ledger.stat().st_size > 0),
            "Missing original ledger",
        )
        with closing(sqlite3.connect(ledger)) as db:
            run_locked(db, manifest, plan, args)


def run_locked(db, manifest, plan, args):
    open_ledger(db, manifest)
    sentinel = OUT / "started.json"
    if sentinel.exists():
        check(
            sentinel.read_text() == canonical(manifest)
            and db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] > 0,
            "Missing attempt history or changed run identity",
        )
    else:
        sentinel.write_text(canonical(manifest))
    ratings = asyncio.run(
        score(
            db, plan, manifest["cap_nano"], LUNA.HTTPTransport(), args.retry_interrupted
        )
    )
    verify_inputs()
    publish(OUT, db, plan, ratings)


if __name__ == "__main__":
    main()
