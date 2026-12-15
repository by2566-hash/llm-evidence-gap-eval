"""Prospective compact Combined Dev experiment. Default is a no-inference preflight."""
import argparse
import asyncio
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import candidate
from panel import FAMILIES, panel
from scoring import ARMS, aggregate, blind_reviews, score_reviews, development_decision
from src.contracts import canonical, digest
from src.flash_pilot import BudgetTransport, MODEL_PRICING
from src.model import Config, HTTPTransport, Model, load_dotenv
from src.pipeline import Runner, VERSION
from src.storage import Ledger

CFG = Config(model="deepseek-v4-pro", release_tag="DeepSeek-V4-Pro", thinking=False, max_tokens=6000)
BOUND = 32768
PRICES = {CFG.model: (*MODEL_PRICING[CFG.model][:2], BOUND)}
CEILING = PRICES[CFG.model][0] * BOUND + PRICES[CFG.model][1] * CFG.max_tokens


def identity(items):
    files = [HERE / n for n in ("study.py", "candidate.py", "panel.py", "scoring.py", "PROTOCOL.md")]
    files += [ROOT / "src" / (n + ".py") for n in ("contracts", "closure", "gap_report", "model",
              "pipeline", "spans", "storage", "flash_pilot", "judge")]
    return digest({"files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                   "model": asdict(CFG), "pipeline": VERSION, "arms": ARMS,
                   "items": [[it.family, it.condition, digest(it.case), digest(it.pool), it.positive,
                              [sorted(s) for s in it.proofs]] for it in items]})


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    os.replace(tmp, path)


class CompleteStream:
    def __init__(self, upstream):
        self.upstream = upstream

    async def stream(self, config, body):
        usage = {}
        try:
            async for chunk in self.upstream.stream(config, body):
                if chunk.get("usage"):
                    usage = chunk["usage"]
                yield chunk
        except ValueError as exc:
            raise RuntimeError("Broken provider stream") from exc
        inp, out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        if not (0 < inp <= BOUND and 0 < out <= config.max_tokens and usage.get("total_tokens") == inp + out):
            raise RuntimeError("Missing or inconsistent provider usage; retained reservation")


class Meter:
    def __init__(self, transport):
        self.transport = transport
        self.units = Counter()

    async def stream(self, config, body):
        if len(canonical(body).encode()) + 2048 > BOUND:
            raise RuntimeError("Request too large for its reservation")
        async for chunk in self.transport.stream(config, body):
            if chunk.get("usage"):
                u = chunk["usage"]
                self.units.update(requests=1, prompt_tokens=u["prompt_tokens"],
                                  completion_tokens=u["completion_tokens"])
            yield chunk


def errors(exc):
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for child in exc.exceptions for leaf in errors(child)]
    return [exc]


async def run_item(it, arm, directory, transport):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "result.json"
    row = (json.loads(path.read_text()) if path.exists() else
           {"case_id": it.case.case_id, "arm": arm, "trace": {}, "usage": {}, "errors": {}})
    stages = ("diagnosis", "selection", "repair") if it.condition == "incomplete" else ("diagnosis",)
    for stage in stages:
        if stage in row["errors"]:
            break
        if stage in row:
            continue
        meter = Meter(transport)
        model = Model(Ledger(directory), CFG, meter)
        runner = Runner(model)
        started = time.monotonic()
        try:
            if stage == "diagnosis":
                if arm == "compact":
                    key, d = await candidate.run(model, it.case, row["trace"])
                else:
                    key, d = await runner.run(it.case, arm, allow_edit=False, reread=True)
                row.update(run_id=key, diagnosis=d.model_dump(mode="json"))
            elif stage == "selection":
                key, picked = await runner.select(row["run_id"], it.case, lambda: it.pool)
                row.update(selection_key=key, selection=picked)
            else:
                d = await runner.answer_selected(it.case, row["selection_key"])
                row["repair"] = d.model_dump(mode="json")
        except Exception as exc:
            leaves = errors(exc)
            if not all(isinstance(leaf, ValueError) for leaf in leaves):
                raise
            row["errors"][stage] = [str(e) for e in leaves]
        # Count logical tokens at every stage, including cache replays and provider
        # responses rejected for length or JSON. The separate budget counts physical usage.
        units = Counter({"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
        units.update(meter.units)
        for call in model.calls:
            if call["cached"]:
                u = call["usage"]
                units.update(requests=1, prompt_tokens=u["prompt_tokens"], completion_tokens=u["completion_tokens"])
        row["usage"][stage] = dict(units, seconds=round(time.monotonic()-started, 3))
        row.setdefault("calls", {})[stage] = model.calls
        write(path, canonical(row))
        if stage in row["errors"]:
            break
    return row


def budget(db):
    if not db.exists():
        return 0, 0
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute("SELECT COALESCE(SUM(amount),0), COALESCE(SUM(amount=?),0) FROM reservations",
                            (CEILING,)).fetchone()


async def execute(items, key, directory, cap, upstream):
    directory.mkdir(parents=True, exist_ok=True)
    db = directory / "budget.sqlite3"
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if budget(db)[1]:
            raise RuntimeError("Outstanding reservation; reconcile before continuing")
        bounded = BudgetTransport(db, CompleteStream(upstream), cap_nanodollars=int(cap * 10**9),
                                  expected_config=CFG, pricing=PRICES, max_concurrency=1)
        order = list(items)
        random.Random(9381).shuffle(order)
        rows = {}
        for index, it in enumerate(order):
            shift = index % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                rows[arm, it.case.case_id] = await run_item(it, arm, directory / arm / it.case.case_id, bounded)
        summary = aggregate(items, rows)
        jobs, _ = blind_reviews(items, rows, key)
        write(directory / "blind_review.jsonl", "".join(canonical({"alias": a, **jobs[a]})+"\n" for a in sorted(jobs)))
        used, held = budget(db)
        summary.update(protocol=key, conservative_cost_usd=used/1e9, outstanding=held,
                       blind_jobs=len(jobs), semantic_metrics="pending independent ratings")
        write(directory / "summary.json", json.dumps(summary, indent=2))
        return summary


def panel_checks(items):
    if len(items) != 4 * len(FAMILIES) or len({x.case.case_id for x in items}) != len(items):
        raise ValueError("Invalid panel cardinality")
    hits = 0
    ties = 0
    positions = Counter()
    span_counts = []
    for i in range(len(FAMILIES)):
        group = {x.condition: x for x in items if x.family == i}
        for first, second in (("complete", "incomplete"), ("repair-correct", "repair-ineffective")):
            if len(group[first].case.sentences) != len(group[second].case.sentences):
                raise ValueError("Span count reveals the label within a pair")
        for x in group.values():
            span_counts.append(len(x.case.sentences))
            if any(not g <= set(x.case.texts()) for g in x.proofs):
                raise ValueError("Unbound reference citation")
        x = group["incomplete"]
        # Question-only Jaccard; ties follow the preassigned option order.
        q = set(re.findall(r"\w+", x.case.question.casefold()))
        scores = []
        for choice in x.pool.options:
            words = set(re.findall(r"\w+", choice.text.casefold()))
            scores.append(len(q & words)/len(q | words))
        best = scores.index(max(scores))
        ties += scores.count(max(scores)) > 1
        hits += x.pool.options[best].id == x.positive
        positions[[o.id for o in x.pool.options].index(x.positive)] += 1
    return {"min_max_spans": [min(span_counts), max(span_counts)],
            "positive_positions": dict(sorted(positions.items())),
            "question_only_selector_correct": hits, "top_score_ties": ties}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--ratings", type=Path, help="Score a completed blind JSONL return")
    parser.add_argument("--max-usd", type=Decimal)
    args = parser.parse_args()
    if args.live != (args.max_usd is not None) or (args.live and
            (not args.max_usd.is_finite() or args.max_usd <= 0)):
        parser.error("--live requires a positive finite --max-usd")
    items = panel()
    checks = panel_checks(items)
    key = identity(items)
    if key != (HERE / "protocol.sha256").read_text().strip():
        raise SystemExit("Protocol mismatch")
    out = ROOT / "runs" / "compact_combined_dev" / key
    if args.live:
        load_dotenv(ROOT / ".env")
        if not os.environ.get(CFG.key_env):
            raise SystemExit("Missing DeepSeek API key")
        try:
            socket.getaddrinfo("api.deepseek.com", 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise SystemExit("Cannot resolve api.deepseek.com; no requests started.") from exc
        result = asyncio.run(execute(items, key, out, args.max_usd, HTTPTransport()))
    elif args.ratings:
        if not (out / "summary.json").exists():
            raise SystemExit("Incomplete live study")
        rows = {(a, i.case.case_id): json.loads((out / a / i.case.case_id / "result.json").read_text())
                for i in items for a in ARMS}
        jobs, mapping = blind_reviews(items, rows, key)
        result = score_reviews(items, rows, jobs, mapping, args.ratings)
        result["development_decision"] = development_decision(result, aggregate(items, rows)["arms"])
        result["protocol"] = key
        result["ratings_sha256"] = hashlib.sha256(args.ratings.read_bytes()).hexdigest()
        write(out / ("scored_" + result["ratings_sha256"] + ".json"), json.dumps(result,indent=2))
    else:
        result = {"protocol": key, "families": len(FAMILIES), "cases": len(items), "arms": ARMS,
                  "diagnoses": len(items)*len(ARMS), "selections": len(FAMILIES)*len(ARMS),
                  "repairs": len(FAMILIES)*len(ARMS), **checks, "live_calls": 0}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
