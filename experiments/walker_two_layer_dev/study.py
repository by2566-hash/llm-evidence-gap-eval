"""Paired Dev Walker experiment. Default command is a read-only offline report."""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from audit import WalkerModel, literal
from panel import load_panel
from src.closure import parse_date_parts
from src.batch import inspect_budget
from src.contracts import LinkActions, Path as Proof, digest
from src.flash_pilot import BudgetTransport
from src.model import Config, HTTPTransport, Model, load_dotenv
from src.pipeline import Runner, VERSION
from src.storage import Ledger

CONFIG = Config(model="deepseek-v4-pro", release_tag="DeepSeek-V4-Pro", max_tokens=6000, thinking=False)
ARMS = ("baseline", "two_layer")


def identity(packets):
    files = [HERE / n for n in ("study.py", "panel.py", "audit.py")]
    files.extend(ROOT / "src" / n for n in ("pipeline.py", "contracts.py", "closure.py",
                 "gap_report.py", "model.py", "storage.py", "flash_pilot.py", "spans.py", "batch.py"))
    return digest({
        "files": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "model": asdict(CONFIG),
        "packets": [(p.name, p.group, digest(p.case), digest(p.path), p.target, p.keep,
                     p.historical_actions) for p in packets],
    })


def observation(p, kept):
    return {"packet": p.name, "group": p.group, "source": "archive" if p.historical_actions is not None
            else "constructed", "expect_keep": p.keep, "kept": kept}


def summarize(rows):
    counts = Counter()
    for r in rows:
        if r["kept"] is None:
            counts["error_positive" if r["expect_keep"] else "error_negative"] += 1
        elif r["expect_keep"]:
            counts["correct_keep" if r["kept"] else "false_revoke"] += 1
        else:
            counts["false_keep" if r["kept"] else "correct_revoke"] += 1
    return {"planned": len(rows), **counts}


def surface_or_date(value, text):
    if literal(value, text):
        return True
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        wanted = parse_date_parts(value)
    except ValueError:
        return False
    # Only complete, equivalent dates qualify. A coincident year is insufficient.
    words = text.split()
    for i in range(len(words)):
        for width in (1, 2, 3):
            phrase = " ".join(words[i:i + width]).strip(".,;()[]")
            try:
                if parse_date_parts(phrase) == wanted:
                    return True
            except ValueError:
                continue
    return False


def offline(packets):
    literals, dates, historical = [], [], []
    for p in packets:
        edge = p.path.links[p.target]
        literals.append(observation(p, literal(edge.value, p.case.texts()[edge.span])))
        dates.append(observation(p, surface_or_date(edge.value, p.case.texts()[edge.span])))
        if p.historical_actions is not None:
            checked = LinkActions(actions=p.historical_actions).apply(p.path)
            historical.append(observation(p, edge in checked.path.links))
    return {"literal_on_full_span": summarize(literals),
            "literal_archive_only": summarize([r for r in literals if r["source"] == "archive"]),
            "literal_or_normalized_date": summarize(dates),
            "date_details": dates,
            "historical_walkers_mixed_profiles": summarize(historical),
            "literal_details": literals, "historical_details": historical}


async def run_one(p, arm, folder, transport):
    ledger = Ledger(folder)
    base = {"input": digest(p.case), "config": asdict(CONFIG), "pipeline": VERSION}
    reader_key = digest([base, "reader"])
    ledger.write("stage2_reader", reader_key, {"input": digest(p.case), "paths": [p.path.model_dump(mode="json")]})
    adapter = WalkerModel(Model(ledger, CONFIG, transport), arm)
    result = observation(p, None)
    try:
        run_id, diagnosis = await Runner(adapter).run(
            p.case, "combined", from_stage2=reader_key, allow_edit=False, reread=False)
        record = ledger.read("stage3_walker", run_id)["data"]
        checked = Proof.model_validate(record["checks"][0]["path"])
        result.update(kept=p.path.links[p.target] in checked.links, decision=diagnosis.decision,
                      actions=record["checks"][0]["actions"])
    except* ValueError as group:
        # Malformed model responses remain in the planned denominator.
        result["schema_errors"] = [str(exc) for exc in group.exceptions]
    result.update(arm=arm, findings=adapter.findings, calls=adapter.calls)
    return result


def write_result(path, row):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, ensure_ascii=False, indent=2))
    os.replace(temp, path)


async def live(packets, key, max_usd):
    if not max_usd.is_finite() or max_usd <= 0:
        raise ValueError("A positive finite budget in USD is required")
    load_dotenv(ROOT / ".env")
    if not os.environ.get(CONFIG.key_env):
        raise RuntimeError(f"Missing {CONFIG.key_env}")
    out = ROOT / "runs" / "walker_two_layer_dev" / key
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = out / "budget.sqlite3"
        transport = BudgetTransport(budget, HTTPTransport(), cap_nanodollars=int(max_usd * 10**9),
                                    expected_config=CONFIG, max_concurrency=1)
        # Balance order within pairs, shuffle packet order, and persist each original response.
        order = list(packets)
        random.Random(1011).shuffle(order)
        rows = {arm: {} for arm in ARMS}
        for i, p in enumerate(order):
            for arm in (ARMS if i % 2 == 0 else reversed(ARMS)):
                folder = out / p.name / arm
                result_path = folder / "result.json"
                if result_path.exists():
                    row = json.loads(result_path.read_text())
                else:
                    row = await run_one(p, arm, folder, transport)
                    write_result(result_path, row)
                rows[arm][p.name] = row
        paired = Counter()
        for p in packets:
            a, b = (rows[arm][p.name]["kept"] for arm in ARMS)
            if a is None or b is None:
                paired["incomplete_pair"] += 1
            elif a == b:
                paired["both_correct" if a == p.keep else "both_wrong"] += 1
            else:
                paired["candidate_win" if b == p.keep else "baseline_win"] += 1
        summary = {"protocol": key, "arms": {}, "by_source": {}, "usage": {}, "paired": paired}
        for arm in ARMS:
            arm_rows = list(rows[arm].values())
            summary["arms"][arm] = summarize(arm_rows)
            calls = [c for r in arm_rows for c in r["calls"]]
            summary["usage"][arm] = {
                "logical_calls": len(calls), "local_cache_hits": sum(c["cached"] for c in calls),
                "prompt_tokens_in_recorded_replies": sum((c.get("usage") or {}).get("prompt_tokens", 0) for c in calls),
                "completion_tokens_in_recorded_replies": sum((c.get("usage") or {}).get("completion_tokens", 0) for c in calls),
            }
            summary["by_source"][arm] = {
                source: summarize([r for r in rows[arm].values() if r["source"] == source])
                for source in ("archive", "constructed")}
        total, unsettled, settled = inspect_budget(budget, CONFIG.max_tokens, CONFIG.model)
        summary["budget"] = {"total_usd": total, "unsettled": unsettled, "settled_usd": settled}
        write_result(out / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-usd", type=Decimal)
    args = parser.parse_args()
    if args.live != (args.max_usd is not None):
        parser.error("--live and --max-usd are used together")
    packets = load_panel(ROOT)
    key = identity(packets)
    if (HERE / "protocol.sha256").read_text().strip() != key:
        raise SystemExit("Panel or implementation differs from the registered Dev experiment")
    if args.live:
        asyncio.run(live(packets, key, args.max_usd))
    else:
        print(json.dumps({"protocol": key, "model_calls": 0, **offline(packets)}, indent=2))


if __name__ == "__main__":
    main()
