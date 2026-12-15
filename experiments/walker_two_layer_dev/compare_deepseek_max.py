"""Compare DeepSeek V4-Pro max reasoning against archived non-thinking Dev Walker calls."""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, replace
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory

import study
from audit import WalkerModel
from src.contracts import Path as Proof, canonical, digest
from src.flash_pilot import BudgetTransport, MODEL_PRICING
from src.model import HTTPTransport, Model, load_dotenv
from src.pipeline import Runner, VERSION
from src.storage import Ledger

CONFIG = replace(study.CONFIG, thinking=True)
EFFORT = "max"
STAGE = "walker_two_layer_dev"
# Use the project's peak uncached rates and bound the size of these fixed inputs.
PRICING = {CONFIG.model: (*MODEL_PRICING[CONFIG.model][:2], 32_768)}


def wire_body(body, reference):
    original = dict(body, thinking={"type": "disabled"})
    key = digest({"wire_schema": 1, "prompt_revision": 1, "stage": STAGE,
                  "config": asdict(study.CONFIG), "body": original})
    if key != reference["calls"][0]["key"]:
        raise RuntimeError("Walker messages differ from the historical call")
    if body["thinking"] != {"type": "enabled"}:
        raise RuntimeError("Thinking must be enabled")
    wire = dict(body, reasoning_effort=EFFORT)
    if len(canonical(wire).encode()) + 2048 > PRICING[CONFIG.model][2]:
        raise RuntimeError("Input exceeds the conservative reservation bound")
    return wire


class Wire:
    def __init__(self, reference, network):
        self.reference, self.network = reference, network
        self.receipt = {}

    async def stream(self, config, body):
        wire = wire_body(body, self.reference)
        if self.network is None:
            # Offline use only. No simulated reply enters the live ledger.
            yield {"choices": [{"delta": {"content": canonical(self.reference["findings"])},
                                "finish_reason": "stop"}]}
            return
        try:
            async for chunk in self.network.stream(config, wire):
                if chunk.get("usage"):
                    self.receipt["usage"] = chunk["usage"]
                if chunk.get("model"):
                    self.receipt["model"] = chunk["model"]
                for choice in chunk.get("choices", ()):
                    if choice.get("finish_reason"):
                        self.receipt["finish_reason"] = choice["finish_reason"]
                yield chunk
        except ValueError as exc:
            raise RuntimeError("Invalid or interrupted API stream") from exc


async def packet_result(p, directory, transport):
    ledger = Ledger(directory)
    base = {"input": digest(p.case), "config": asdict(CONFIG), "pipeline": VERSION}
    reader = digest([base, "reader"])
    ledger.write("stage2_reader", reader, {"input": digest(p.case),
                 "paths": [p.path.model_dump(mode="json")]})
    adapter = WalkerModel(Model(ledger, CONFIG, transport), "two_layer")
    row = study.observation(p, None)
    try:
        run_id, diagnosis = await Runner(adapter).run(
            p.case, "combined", from_stage2=reader, allow_edit=False, reread=False)
        record = ledger.read("stage3_walker", run_id)["data"]
        checked = Proof.model_validate(record["checks"][0]["path"])
        row.update(kept=p.path.links[p.target] in checked.links, decision=diagnosis.decision)
    except* ValueError as group:
        row["errors"] = [str(e) for e in group.exceptions]
    row.update(findings=adapter.findings, calls=adapter.calls)
    return row


def target_relation(p, row):
    edge = p.path.links[p.target]
    findings = (row.get("findings") or {}).get("findings", [])
    found = [f["relation"] for f in findings if
             (f["index"], f["node"], f["span"]) == (p.target, edge.node, edge.span)]
    return found[0] if len(found) == 1 else None


def scores(packets, rows):
    data = list(rows.values())
    raw = [target_relation(p, rows[p.name]) for p in packets]
    return {**study.summarize(data), "valid": sum(r["kept"] is not None for r in data),
            "strict_correct": sum(r["kept"] == r["expect_keep"] for r in data),
            "raw_relation_available": sum(v is not None for v in raw),
            "raw_relation_correct": sum(v is not None and (v == "supported") == p.keep
                                        for p, v in zip(packets, raw))}


async def main_run(cap):
    packets = study.load_panel(study.ROOT)
    protocol = study.identity(packets)
    if protocol != (study.HERE / "protocol.sha256").read_text().strip():
        raise RuntimeError("Registered study has changed")
    archive = study.ROOT / "runs" / "walker_two_layer_dev" / protocol
    references = {}
    with TemporaryDirectory() as tmp:
        for p in packets:
            ref = json.loads((archive / p.name / "two_layer" / "result.json").read_text())
            if (ref["packet"], ref["expect_keep"], ref["arm"]) != (p.name, p.keep, "two_layer"):
                raise RuntimeError(f"Reference mismatch for {p.name}")
            replay = await packet_result(p, Path(tmp) / p.name, Wire(ref, None))
            if (replay["kept"] != ref["kept"] or replay["findings"] != ref["findings"]
                    or len(replay["calls"]) != 1):
                raise RuntimeError(f"Replay mismatch for {p.name}")
            references[p.name] = ref
    key = digest([protocol, hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  asdict(CONFIG), EFFORT, digest(references)])
    summary = {"protocol": key, "source_protocol": protocol, "model": CONFIG.model,
               "reasoning_effort": EFFORT, "matched_inputs": len(packets),
               "max_tokens": CONFIG.max_tokens, "thinking_off": scores(packets, references)}
    if cap is None:
        return {**summary, "live_calls": 0}
    load_dotenv(study.ROOT / ".env")
    if not os.environ.get(CONFIG.key_env):
        raise RuntimeError(f"Missing {CONFIG.key_env}")
    try:
        socket.getaddrinfo("api.deepseek.com", 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SystemExit("Cannot resolve api.deepseek.com before the run.") from exc
    out = study.ROOT / "runs" / "walker_deepseek_max_dev" / key
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    db = out / "budget.sqlite3"
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for p in packets:
            folder = out / p.name
            result_file = folder / "result.json"
            if result_file.exists():
                row = json.loads(result_file.read_text())
            else:
                wire = Wire(references[p.name], HTTPTransport())
                transport = BudgetTransport(db, wire,
                    cap_nanodollars=int(cap * 10**9), expected_config=CONFIG,
                    pricing=PRICING, max_concurrency=1)
                row = await packet_result(p, folder, transport)
                row["provider_receipt"] = wire.receipt
                study.write_result(result_file, row)
            results[p.name] = row
        summary["thinking_max"] = scores(packets, results)
        summary["output_limit_reached"] = [p.name for p in packets
            if results[p.name]["provider_receipt"].get("finish_reason") == "length"]
        pairs = Counter()
        for p in packets:
            a, b = references[p.name]["kept"], results[p.name]["kept"]
            pairs[f"{state(a, p.keep)}_to_{state(b, p.keep)}"] += 1
        summary["strict_paired_transitions"] = pairs
        summary["by_packet"] = {
            p.name: {"expect_keep": p.keep, "off_kept": references[p.name]["kept"],
                     "max_kept": results[p.name]["kept"],
                     "off_relation": target_relation(p, references[p.name]),
                     "max_relation": target_relation(p, results[p.name])} for p in packets}
        with sqlite3.connect(db) as conn:
            total, unresolved = conn.execute(
                "SELECT SUM(amount), SUM(amount = ?) FROM reservations",
                (transport_ceiling(),)).fetchone()
        summary.update(conservative_budget_usd=total / 1e9, outstanding_reservations=unresolved)
        study.write_result(out / "summary.json", summary)
    return summary


def state(value, expected):
    if value is None:
        return "error"
    return "correct" if value == expected else "wrong"


def transport_ceiling():
    input_rate, output_rate, bound = PRICING[CONFIG.model]
    return bound * input_rate + CONFIG.max_tokens * output_rate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-usd", type=Decimal)
    args = parser.parse_args()
    if args.live != (args.max_usd is not None):
        parser.error("--live requires an explicit --max-usd")
    if args.live and (not args.max_usd.is_finite() or args.max_usd <= 0):
        parser.error("--max-usd must be positive and finite")
    print(json.dumps(asyncio.run(main_run(args.max_usd)), indent=2))
