"""Small one-pass comparison. Without flags, perform only input and protocol checks."""

import argparse
import asyncio
from decimal import Decimal
import fcntl
import hashlib

# ruff: noqa: E402
import json
import os
from pathlib import Path
import random
import socket
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "structured_verify_dev"))
import run as sv
from src.contracts import canonical, digest
from src.pipeline import Runner
from challenges import panel, TASKS
from logic import diagnose
from measure import assess

ARMS = ("structured", "logic")


def identity():
    files = [
        HERE / p
        for p in (
            "logic.py",
            "challenges.py",
            "measure.py",
            "study_logic.py",
            "PROTOCOL.md",
        )
    ]
    files.append(sv.ROOT / "src/judge.py")
    return digest(
        [
            sv.identity(),
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        ]
    )


def preflight():
    items = list(panel())
    assert len(items) == len({c.case_id for _, _, c, _, _ in items}) == 18
    for i, task in enumerate(TASKS):
        a, b, c = [entry for entry in items if entry[0] == i]
        assert a[2].sentences == b[2].sentences[:-1] == c[2].sentences[:-1]
        assert (
            b[2].sentences[-1].text == task.options[0]
            and c[2].sentences[-1].text == task.options[1]
        )
        assert all(1 <= k <= len(a[2].sentences) for k in task.proof)
        assert (
            next(opt.text for opt in a[3].options if opt.id == a[4]) == task.options[0]
        )
    return items


async def trial(out, key, model, rep, arm, item, transport):
    i, v, case, pool, _ = item
    folder = out / model / f"round-{rep}" / case.case_id / arm
    journal = sv.Journal(
        sv.Ledger(folder), sv.MODELS[model], transport, folder / "calls"
    )
    row = dict(
        protocol=key,
        model=model,
        rep=rep,
        family=i,
        variant=v,
        case=case.case_id,
        arm=arm,
    )
    runner = Runner(journal)
    stage = "diagnosis"
    try:
        if arm == "structured":
            seal, d = await runner.run(
                case, "structured", allow_edit=False, reread=False
            )
        else:
            seal, d, row["trace"] = await diagnose(journal, case)
        row[stage] = d.model_dump(mode="json")
        if v == "missing":
            stage = "selection"
            sel, row["pick"] = await runner.select(seal, case, lambda: pool)
            stage = "repair"
            answer = await runner.answer_selected(case, sel)
            row[stage] = answer.model_dump(mode="json")
    except ValueError as exc:
        row["error"] = {stage: str(exc)}
    row["calls"] = journal.calls
    path = folder / "result.json"
    if path.exists():
        if path.read_text() != canonical(row):
            raise RuntimeError("Receipt replay inconsistent with completed result")
    else:
        sv.write(path, canonical(row))
    return row


async def execute(out, key, items, cap, upstream, rounds=sv.ROUNDS):
    out.mkdir(parents=True, exist_ok=True)
    db = out / "budget.sqlite3"
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sv.get_budget(db)[1] or next(out.rglob("*.pending"), None):
            raise RuntimeError("Reconcile unresolved provider request before resuming")
        clients = {
            m: sv.BudgetTransport(
                db,
                sv.CompleteStream(upstream),
                cap_nanodollars=int(cap * 10**9),
                pricing=sv.PRICES,
                expected_config=cfg,
                max_concurrency=1,
            )
            for m, cfg in sv.MODELS.items()
        }
        rows = []
        for rep in rounds:
            order = list(items)
            random.Random(9301 + rep).shuffle(order)
            for j, item in enumerate(order):
                for m in list(sv.MODELS)[:: (-1) ** (rep + j)]:
                    for arm in ARMS[:: (-1) ** (rep + j + int(m == "flash"))]:
                        rows.append(
                            await trial(out, key, m, rep, arm, item, clients[m])
                        )
        used, held = sv.get_budget(db)
        if held or next(out.rglob("*.pending"), None):
            raise RuntimeError("Unresolved reservation or receipt")
        report, jobs = assess(rows, items)
        report.update(protocol=key, conservative_usd=used / 1e9, outstanding=held)
        for name, records in (("reviews", jobs), ("records", rows)):
            sv.write(
                out / (name + ".jsonl"),
                "".join(canonical(entry) + "\n" for entry in records),
            )
        sv.write(out / "summary.json", json.dumps(report, indent=2))
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-usd", type=Decimal)
    p.add_argument("--ratings", type=Path)
    args = p.parse_args()
    if (
        args.live != (args.max_usd is not None)
        or args.live
        and (args.ratings or not args.max_usd.is_finite() or not 0 < args.max_usd <= 2)
    ):
        p.error("Use --live --max-usd 2 or --ratings FILE separately")
    items = preflight()
    key = identity()
    if key != (HERE / "protocol.sha256").read_text().strip():
        raise SystemExit("Protocol mismatch")
    out = sv.ROOT / "runs" / "compact_logic_dev" / key
    if args.live:
        socket.getaddrinfo("api.deepseek.com", 443, type=socket.SOCK_STREAM)
        sv.load_dotenv(sv.ROOT / ".env")
        if not os.environ.get("DEEPSEEK_API_KEY"):
            raise SystemExit("Missing provider credential")
        report = asyncio.run(execute(out, key, items, args.max_usd, sv.HTTPTransport()))
        print(out)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "groups",
                        "conservative_usd",
                        "outstanding",
                        "semantic_metrics",
                    )
                },
                indent=2,
            )
        )
    elif args.ratings:
        rows = [json.loads(x) for x in (out / "records.jsonl").read_text().splitlines()]
        expected = {
            (m, r, c.case_id, a)
            for m in sv.MODELS
            for r in sv.ROUNDS
            for _, _, c, _, _ in items
            for a in ARMS
        }
        if (
            len(rows) != len(expected)
            or any(x["protocol"] != key for x in rows)
            or {(x["model"], x["rep"], x["case"], x["arm"]) for x in rows} != expected
        ):
            raise ValueError("Unmatched plan")
        for row in rows:
            original = (
                out
                / row["model"]
                / ("round-" + str(row["rep"]))
                / row["case"]
                / row["arm"]
                / "result.json"
            )
            if json.loads(original.read_text()) != row:
                raise ValueError("Inconsistent trial record")
        report, _ = assess(rows, items, args.ratings)
        report.update(
            protocol=key,
            ratings_sha=hashlib.sha256(args.ratings.read_bytes()).hexdigest(),
        )
        sv.write(
            out / ("rated-" + report["ratings_sha"] + ".json"),
            json.dumps(report, indent=2),
        )
        print(json.dumps(report["groups"], indent=2))
    else:
        print(
            dict(
                protocol=key,
                families=len(TASKS),
                cases=len(items),
                models=list(sv.MODELS),
                rounds=sv.ROUNDS,
                arms=ARMS,
                planned_diagnoses=216,
                planned_selections=72,
                planned_repairs=72,
                live_calls=0,
            )
        )


if __name__ == "__main__":
    main()
