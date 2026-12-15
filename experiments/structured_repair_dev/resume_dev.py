"""Resume the interrupted E10/E13 schedule. Offline audit unless --live is explicit."""

import argparse
import asyncio
from collections import Counter
from contextlib import closing
import errno
import fcntl
import hashlib
from http.client import IncompleteRead, RemoteDisconnected
import json
import os
from pathlib import Path
import sqlite3
import ssl
from urllib.error import HTTPError, URLError
from zipfile import ZipFile, ZIP_DEFLATED

import live_dev as dev

sv = dev.sv
KEY = "421fb2216b9eb834d90e6f7504d5963279f5c10a34870e2003ea5420e4145df5"
ROOT = sv.ROOT / "runs" / "structured_repair_dev" / KEY
FIRST = Path("e10/flash/round-1/5/structured/effective/B/calls/00-structured.pending")
REQUEST = "f62156d8fd971347f318284ebc56184c820f60adf73c4da23f677bf3b1c0315d"
RECEIPTS = "3331da6a40c5334d7aafa188bfc8d11a9ee57afb441cd9fd834db2ce8e349655"
LEDGER = "c0277ff686d9a48ab2ab523fdd84dd073400a4880cc8ef73dac99fd676ca92ff"
CAP = 2_000_000_000  # nanodollars, shared and cumulative
DELAYS = (2, 4)  # three physical attempts per position, including the interrupted one
RECOVERY = Path("recovery_01")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sql(path, statement):
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(path) + suffix)
        require(not sidecar.exists() or not sidecar.stat().st_size, f"Inspect {sidecar} first")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        return db.execute(statement).fetchall()


def reservations(out):
    return sql(out / "budget.sqlite3", "SELECT rowid,amount FROM reservations ORDER BY rowid")


def active_markers(out):
    return [p.relative_to(out) for name in dev.NUM for p in (out / name).rglob("*.pending")]


def first_event():
    return dict(row=87, marker=str(FIRST), request=REQUEST, attempt=1,
                error="ConnectionResetError", errno=54, retryable=True,
                held=17_030_400, source="owner traceback and original ledger")


def checkpoint(out):
    """Called under the original exclusive lock, before the first resumed dispatch."""
    folder = out / RECOVERY
    folder.mkdir(exist_ok=True)
    archive = folder / "pre_recovery.zip"
    if not archive.exists():
        require(len(reservations(out)) == 87 and (out / FIRST).is_file(), "Missing baseline")
        files = sorted(p for p in out.rglob("*") if p.is_file() and folder not in p.parents)
        tmp = archive.with_suffix(".tmp")
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for path in files:
                z.write(path, path.relative_to(out))
        with ZipFile(tmp) as z:
            require(all(z.read(str(p.relative_to(out))) == p.read_bytes() for p in files),
                    "Checkpoint differs")
        tmp.replace(archive)
    manifest = folder / "baseline.json"
    if not manifest.exists():
        require(len(reservations(out)) == 87 and (out / FIRST).is_file(), "Missing checkpoint hash")
        with ZipFile(archive) as z:
            require(all(z.read(name) == (out / name).read_bytes() for name in z.namelist()),
                    "Unregistered checkpoint differs")
        sv.write(manifest, dev.canonical(dict(protocol=KEY, sha256=sha(archive), incident=first_event())))


def amount(receipt, model):
    usage = receipt["usage"]
    inp, comp = usage["prompt_tokens"], usage["completion_tokens"]
    cfg = sv.MODELS[model]
    require(receipt["server_model"] == cfg.model and not receipt["local_cache_hit"],
            "Unexpected provider or cache hit")
    require(0 < inp <= sv.BOUND and 0 < comp <= cfg.max_tokens and inp + comp == usage["total_tokens"],
            "Unverifiable usage")
    a, b, _ = sv.PRICES[cfg.model]
    return a * inp + b * comp


def audit(out):
    require(__debug__ and dev.identity() == KEY == (dev.HERE / "protocol.sha256").read_text().strip(),
            "Frozen protocol mismatch or assertions disabled")
    folder = out / RECOVERY
    db = reservations(out)
    require(dev.digest(db[:87]) == LEDGER, "Original ledger prefix changed")
    registered = (folder / FIRST).is_file()
    if registered or (folder / "baseline.json").exists():
        manifest = json.loads((folder / "baseline.json").read_bytes())
        require(manifest == dict(protocol=KEY, sha256=sha(folder / "pre_recovery.zip"),
                                 incident=first_event()), "Checkpoint mismatch")
    if not registered:
        require(len(db) == 87 and active_markers(out) == [FIRST], "Unexpected initial state")
        require(not (out / FIRST.with_suffix(".json")).exists(), "Interrupted call has a receipt")
        require(not sql(out / FIRST.parent.parent / "cache.db", "SELECT key FROM cache"),
                "Interrupted call has a cached reply")
    original = (folder if registered else out) / FIRST
    require(original.read_text() == REQUEST, "Interrupted request mismatch")

    events = [first_event()] + [json.loads(p.read_bytes()) for p in sorted(folder.glob("network-*.json"))]
    held, attempts = {}, Counter()
    unfinished = {}
    for event in events:
        marker = Path(event["marker"])
        row = event["row"]
        require(not marker.is_absolute() and ".." not in marker.parts and marker.parts[0] in dev.NUM
                and marker.suffix == ".pending", "Invalid incident location")
        cfg = sv.MODELS[marker.parts[1]]
        a, b, limit = sv.PRICES[cfg.model]
        require(row not in held and 87 <= row <= len(db) and db[row-1] == (row, event["held"])
                and event["held"] == a * limit + b * cfg.max_tokens, "Unknown reserved amount")
        held[row] = event["held"]
        attempts[marker] += 1
        require(attempts[marker] == event["attempt"] <= len(DELAYS)+1, "Invalid attempt count")
        receipt = out / marker.with_suffix(".json")
        if receipt.exists():
            require(json.loads(receipt.read_bytes())["request"] == event["request"],
                    "Recovery receipt mismatch")
        else:
            unfinished[marker] = event

    paths = [f for name in dev.NUM for f in (out / name).rglob("calls/*.json")]
    ordered = sorted(((json.loads(f.read_bytes()), f.relative_to(out)) for f in paths),
                     key=lambda pair: pair[0]["started_ns"])
    require(dev.digest({str(p): sha(out / p) for _,p in ordered[:86]}) == RECEIPTS,
            "Original receipts changed")
    charges = []
    for receipt, path in ordered:
        charges.append(amount(receipt, path.parts[1]))
        if receipt["wire_key"]:
            cache = sql(out / path.parent.parent / "cache.db", "SELECT key,reply FROM cache")
            require(len(cache) == 1 and cache[0][0] == receipt["wire_key"], f"Cache mismatch: {path}")
            saved = json.loads(cache[0][1])
            require(saved["meta"]["usage"] == receipt["usage"], f"Cache usage mismatch: {path}")
            if not receipt["error"]:
                require(json.loads(saved["text"]) == receipt["value"], f"Receipt value mismatch: {path}")
    require(charges == [cost for i,cost in db if i not in held], "Unreconciled ledger or missing receipt")
    total = sum(charges) + sum(held.values())
    require(total <= CAP and len(unfinished) <= 1, "Excess budget or multiple interrupted positions")
    markers = active_markers(out)
    require(len(markers) <= 1 and set(markers) <= unfinished.keys(), "Unknown pending request")
    for marker in markers:
        require((out / marker).read_text() == unfinished[marker]["request"], "Pending hash mismatch")
        require(not sql(out / marker.parent.parent / "cache.db", "SELECT key FROM cache"),
                "Pending position has a cached response")
    return dict(protocol=KEY, receipts=len(paths), by_study=dict(Counter(p.parts[0] for _,p in ordered)),
                settled_usd=sum(charges)/1e9, reserved_unknown_usd=sum(held.values())/1e9,
                exposure_usd=total/1e9, remaining_usd=(CAP-total)/1e9,
                infrastructure_interruptions=len(held), pending=next(iter(unfinished.values()), None))


def transient(exc):
    if isinstance(exc, HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    if isinstance(exc, URLError):
        return transient(exc.reason)
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError, IncompleteRead, RemoteDisconnected, ssl.SSLEOFError)):
        return True
    if isinstance(exc, OSError):
        return exc.errno in (errno.ECONNABORTED, errno.ETIMEDOUT, errno.ECONNRESET)
    return str(exc) == "Broken provider stream" and (
        str(exc.__cause__) == "SSE disconnected before DONE" or isinstance(exc.__cause__, json.JSONDecodeError)
    )


class Meter(sv.BudgetTransport):
    """Capture the actual row reserved by the original guard for this physical attempt."""
    row = None

    def reserve(self, amount):
        self.row = super().reserve(amount)
        return self.row


class Retry:
    def __init__(self, out, meter, pending, sleep):
        self.out, self.meter, self.pending, self.sleep = out, meter, pending, sleep

    async def stream(self, cfg, body):
        while True:
            previous = self.pending
            if previous:
                marker = Path(previous["marker"])
                require(previous["retryable"] and previous["attempt"] <= len(DELAYS),
                        "Retry limit or non-transient failure; inspect incident")
                require((self.out / marker).read_text() == previous["request"] and
                        marker.parts[1] in sv.MODELS and cfg == sv.MODELS[marker.parts[1]],
                        "Retry does not match the interrupted position")
                if "wire_sha256" in previous:
                    require(previous["wire_sha256"] == dev.digest(body), "Retry body changed")
                delay = DELAYS[previous["attempt"] - 1]
                print(f"Retry {previous['attempt']} of {len(DELAYS)} in {delay}s: {marker}", flush=True)
                await self.sleep(delay)
            self.meter.row = None
            try:
                # Do not expose tokens from an incomplete stream to the parser or its cache.
                packets = [packet async for packet in self.meter.stream(cfg, body)]
            except Exception as exc:
                if self.meter.row is None:
                    raise
                markers = active_markers(self.out)
                require(len(markers) == 1, "Cannot identify active request")
                marker = markers[0]
                event = dict(row=self.meter.row, marker=str(marker), request=(self.out / marker).read_text(),
                             attempt=1 if not previous else previous["attempt"] + 1,
                             held=self.meter.ceiling_for(cfg), error=type(exc).__name__,
                             errno=getattr(exc, "errno", None), status=getattr(exc, "code", None),
                             retryable=transient(exc), wire_sha256=dev.digest(body))
                path = self.out / RECOVERY / f"network-{self.meter.row:06d}.json"
                require(not path.exists(), "Duplicate network attempt")
                sv.write(path, dev.canonical(event))
                self.pending = event
                print("Infrastructure interruption", dev.canonical(event), flush=True)
                if not event["retryable"] or event["attempt"] > len(DELAYS):
                    raise RuntimeError("Network attempt stopped; reservation retained") from exc
                continue
            self.pending = None
            if self.meter.row % 25 == 0:
                exposure = sum(cost for _, cost in reservations(self.out)) / 1e9
                print(f"Budget row {self.meter.row}, including holds: ${exposure:.8f} / $2", flush=True)
            for packet in packets:
                yield packet
            return


async def resume(out, network=None, sleep=asyncio.sleep):
    with (out / "lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = audit(out)
        if network is None:
            return state
        pending = state["pending"]
        if pending:
            require(pending["retryable"] and pending["attempt"] <= len(DELAYS),
                    "Retry limit or non-transient failure; inspect incident")
        checkpoint(out)
        # Retain the interrupted marker outside the frozen Journal's active namespace.
        if active_markers(out):
            marker = Path(pending["marker"])
            folder = out / RECOVERY
            if pending["row"] != 87:
                folder = folder / f"row-{pending['row']}"
            dst = folder / marker
            dst.parent.mkdir(parents=True, exist_ok=True)
            require(not dst.exists(), "Attempt marker already archived")
            (out / marker).rename(dst)
        transports = {}
        for model, cfg in sv.MODELS.items():
            meter = Meter(out / "budget.sqlite3", sv.CompleteStream(network), pricing=sv.PRICES,
                          cap_nanodollars=CAP, expected_config=cfg, max_concurrency=1)
            retry = pending if pending and Path(pending["marker"]).parts[1] == model else None
            transports[model] = Retry(out, meter, retry, sleep)
        for study in dev.NUM:
            rows = await dev.collect(out, study, transports, ("pro", "flash"), (1, 2, 3))
            blinded = dev.reviews(rows)
            state = audit(out)
            require(state["by_study"].get(study) == sum(not r["reused"] for r in rows),
                    "Unexpected receipt count")
            summary = dev.summarize(rows)
            summary.update(protocol=KEY, study=study, requests=state["by_study"][study],
                           shared_budget_so_far_usd=state["exposure_usd"], review_requests=len(blinded))
            if study == "e10" and not (out / study / "summary.json").exists():
                require(not state["by_study"].get("e13"), "Missing prior E10 summary")
            for name, data in (("records", rows), ("reviews", blinded)):
                content = "".join(dev.canonical(r) + "\n" for r in data)
                path = out / study / (name + ".jsonl")
                if path.exists():
                    require(path.read_text() == content, f"Existing {name} differ")
                else:
                    sv.write(path, content)
            path = out / study / "summary.json"
            if not path.exists():
                sv.write(path, json.dumps(summary, indent=2))
            else:
                saved = json.loads(path.read_bytes())
                summary["shared_budget_so_far_usd"] = saved["shared_budget_so_far_usd"]
                require(saved == json.loads(json.dumps(summary)), "Existing summary differs")
            print(study, len(rows), "positions,", len(blinded), "review jobs", flush=True)
        require(state["pending"] is None, "Unresolved interruption")
        sv.write(out / RECOVERY / "accounting.json", dev.canonical(state))
        return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Resume under the original shared $2 ceiling")
    args = parser.parse_args()
    network = None
    if args.live:
        sv.load_dotenv(sv.ROOT / ".env")
        if not os.environ.get("DEEPSEEK_API_KEY"):
            raise SystemExit("Missing credential")
        network = sv.HTTPTransport()
    print(json.dumps(asyncio.run(resume(ROOT, network)), indent=2))
