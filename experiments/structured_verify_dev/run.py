"""Prospective shared-draft Dev comparison. Default: offline protocol preflight."""
import argparse
import asyncio
from contextlib import closing
from dataclasses import asdict
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.contracts import Diagnosis, canonical, digest
from src.flash_pilot import BudgetTransport, MODEL_PRICING
from src.model import Config, HTTPTransport, Model, load_dotenv
from src.pipeline import Runner, typed
from src.storage import Ledger
from items import FAMILIES, panel
from results import summarize

sys.path.append(str(ROOT / "experiments/compact_combined_dev"))
from study import BOUND, CompleteStream, write

MODELS = {"pro": Config(model="deepseek-v4-pro", release_tag="DeepSeek-V4-Pro", thinking=False),
          "flash": Config(thinking=False)}
ROUNDS = (1, 2, 3)
TAIL = "For abstentions, copy every distinct citation ID from all of gap_detail.known_facts into top-level citations."
PROMPTS = {"B": "Re-read all evidence and give your final decision. " + TAIL,
           "C": "Re-read all evidence and challenge each proposed gap and citation. " + TAIL}
PRICES = {c.model: (*MODEL_PRICING[c.model][:2], BOUND) for c in MODELS.values()}


def identity():
    files = [HERE / n for n in ("items.py", "run.py", "results.py", "verify_results.py", "PROTOCOL.md")]
    files += [ROOT / "src" / (n + ".py") for n in ("pipeline", "closure", "gap_report", "contracts",
                                                    "storage", "model", "flash_pilot", "spans", "verification")]
    files += [ROOT / "experiments/compact_combined_dev/study.py"]
    return digest({"files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                   "models": {k: asdict(c) for k,c in MODELS.items()}, "rounds": ROUNDS, "prices": PRICES})


def get_budget(path):
    if not path.exists():
        return 0, 0
    ceilings = [PRICES[c.model][0]*BOUND + PRICES[c.model][1]*c.max_tokens for c in MODELS.values()]
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        return db.execute("SELECT COALESCE(SUM(amount),0),COALESCE(SUM(amount IN (?,?)),0) FROM reservations",
                          ceilings).fetchone()


class Observe:
    def __init__(self, upstream):
        self.upstream = upstream
        self.meta = {}

    async def stream(self, cfg, body):
        if len(canonical(body).encode()) + 2048 > BOUND:
            raise RuntimeError("Input exceeds reservation bound before dispatch")
        async for chunk in self.upstream.stream(cfg, body):
            for field in ("usage", "model", "system_fingerprint"):
                if chunk.get(field):
                    self.meta[field] = chunk[field]
            yield chunk


class Journal:
    """Keep every paid or cached call, including schema/JSON failures, before reusing its reply."""
    def __init__(self, ledger, cfg, transport, directory):
        self.config, self.ledger, self.calls = cfg, ledger, []
        self.observer = Observe(transport)
        self.model = Model(ledger, cfg, self.observer)
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    async def ask(self, stage, instruction, payload):
        request = digest([asdict(self.config), stage, instruction, payload])
        dst = self.directory / f"{len(self.calls):02d}-{stage}.json"
        pending = dst.with_suffix(".pending")
        if dst.exists():
            rec = json.loads(dst.read_bytes())
            if rec["request"] != request:
                raise RuntimeError("Stored request does not match the protocol")
        else:
            if pending.exists():
                raise RuntimeError(f"Interrupted call requires receipt reconciliation: {pending}")
            started_ns=time.time_ns()
            pending.write_text(request)
            self.observer.meta = {}
            before = len(self.model.calls)
            try:
                value = await self.model.ask(stage, instruction, payload)
                error = None
            except ValueError as exc:
                value, error = None, str(exc)
            except RuntimeError as exc:
                if str(exc) in ("Run budget cannot cover another request", "Input exceeds reservation bound before dispatch"):
                    pending.unlink()
                raise
            calls = self.model.calls[before:]
            meta = calls[-1] if calls else self.observer.meta
            usage = meta.get("usage")
            if not usage:
                raise RuntimeError("No verifiable token usage; check the receipt")
            rec = {"request": request, "stage": stage, "usage": usage, "local_cache_hit": bool(meta.get("cached")),
                   "value": value, "error": error, "server_model": meta.get("server_model") or meta.get("model"),
                   "fingerprint": meta.get("system_fingerprint"), "wire_key": meta.get("key"),
                   "started_ns": started_ns, "finished_ns": time.time_ns()}
            write(dst, canonical(rec))
            pending.unlink()
        self.calls.append({k:v for k,v in rec.items() if k!="value"})
        if rec["error"] is not None:
            raise ValueError(rec["error"])
        return rec["value"]


async def perform(arm, case, draft, cfg, transport, folder, key):
    unit = folder / case.case_id / arm
    ledger = Ledger(folder / ("ledger-" + arm))
    client = Journal(ledger, cfg, transport, unit / "calls")
    draft_sha = digest(draft) if draft is not None else None
    identity_fields = dict(protocol=key, case=case.case_id, arm=arm, input_sha=digest(case), draft_sha=draft_sha)
    path = unit / "result.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        if any(old.get(k)!=v for k,v in identity_fields.items()):
            raise RuntimeError("Stored stage identity mismatch")
        return old
    error, checklist = None, None
    try:
        if arm in ("A","cost"):
            run_id, diag = await Runner(client).run(case, "structured" if arm=="A" else "certify_fixed",
                                                     allow_edit=False, reread=False)
            if arm=="A":
                checklist = ledger.read("stage3_walker", run_id)["data"]
        else:
            diag = await typed(client, "verify" if arm=="C" else "neutral_reread", PROMPTS[arm],
                               {**case.visible(), "draft": draft}, Diagnosis)
            diag.check(case)
        diagnosis = diag.model_dump(mode="json")
    except ValueError as exc:
        diagnosis, error = None, str(exc)
    out = dict(**identity_fields, diagnosis=diagnosis, error=error, calls=client.calls, checklist=checklist)
    write(path, canonical(out))
    return out


def preflight():
    items = panel()
    assert len(items)==24 and len({x[2].case_id for x in items})==24
    for i,f in enumerate(FAMILIES):
        a,b=[x for x in items if x[0]==i]
        assert a[1] is False and b[1] is True and a[2].question==b[2].question
        assert sum(x.text!=y.text for x,y in zip(a[2].sentences,b[2].sentences,strict=True))==1
        assert len(f.aliases)>0 and 0<len(b[3]) and set(b[3]) <= b[2].texts().keys()
    return items


async def execute(out, key, items, cap, upstream, rounds=ROUNDS, models=MODELS):
    out.mkdir(parents=True, exist_ok=True)
    db = out / "budget.sqlite3"
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if get_budget(db)[1]:
            raise RuntimeError("Outstanding provider reservation; reconcile before resuming")
        transports = {m: BudgetTransport(db, CompleteStream(upstream), cap_nanodollars=int(cap*10**9),
                                          pricing=PRICES, expected_config=MODELS[m], max_concurrency=1) for m in models}
        rows = []
        for rep in rounds:
            order = list(items)
            random.Random(19079 + rep).shuffle(order)
            for idx,(fam,sufficient,case,proof) in enumerate(order):
                names = list(models)
                if (idx+rep)%2: names.reverse()
                for m in names:
                    folder = out / m / f"round-{rep}"
                    async def step(arm,draft=None):
                        return await perform(arm,case,draft,MODELS[m],transports[m],folder,key)
                    first = await step("A")
                    draft = first["diagnosis"]
                    triggered = draft is not None and draft["decision"]=="ANSWER"
                    reviews = {}
                    for arm in (("C","B") if (idx+rep+list(models).index(m))%2 else ("B","C")):
                        if triggered:
                            reviews[arm] = await step(arm,draft)
                    cost = await step("cost")
                    row = dict(model=m, rep=rep, family=fam, case=case.case_id, sufficient=sufficient,
                               triggered=triggered, first=first, reviews=reviews, cost=cost)
                    rows.append(row)
        stats = summarize(rows,items,out,key)
        used,held = get_budget(db)
        stats.update(protocol=key, conservative_usd=used/1e9, outstanding=held)
        write(out / "summary.json",json.dumps(stats,ensure_ascii=False,indent=2))
        return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",action="store_true")
    p.add_argument("--max-usd",type=Decimal)
    args=p.parse_args()
    if args.live != (args.max_usd is not None) or (args.live and
            (not args.max_usd.is_finite() or args.max_usd<=0)):
        p.error("--live requires --max-usd with a positive finite total cap")
    items=preflight()
    key=identity()
    if key!=(HERE/"protocol.sha256").read_text().strip():
        raise SystemExit("Frozen protocol mismatch")
    out=ROOT/"runs"/"structured_verify_dev"/key
    if args.live:
        socket.getaddrinfo("api.deepseek.com",443,type=socket.SOCK_STREAM)
        load_dotenv(ROOT/".env")
        if not os.environ.get("DEEPSEEK_API_KEY"):
            raise SystemExit("Missing DeepSeek API key")
        report=asyncio.run(execute(out,key,items,args.max_usd,HTTPTransport()))
        from verify_results import audit
        acceptance=audit(out,key,items,MODELS,ROUNDS)
        write(out / "acceptance.json",json.dumps(acceptance,ensure_ascii=False,indent=2))
        show=dict(protocol=key,acceptance=acceptance,per_group_findings=str(out/"FINDINGS.md"),
                  summary=str(out/"summary.json"))
    else:
        show=dict(protocol=key,families=len(FAMILIES),cases=len(items),models=list(MODELS),rounds=list(ROUNDS),
                  shared_first_drafts=144,planned_ABC_outcomes=432,matched_cost_comparator=144,live_calls=0)
    print(json.dumps(show,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
