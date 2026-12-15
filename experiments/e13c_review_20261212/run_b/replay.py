"""Read-only audit of E10 & E0. Offline, uses original validators. No live or output switch."""
import asyncio
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

if not __debug__:
    raise RuntimeError("Assertions are required")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/structured_repair_dev"))
import live_dev as dev
from src.contracts import digest
from src.pipeline import Checklist
from src.storage import Ledger

SV = dev.sv
GATE = "open required checklist item"


class Archive(Ledger):
    """Existing raw responses and stage snapshots. No Ledger initializer or on-disk writes."""
    def __init__(self, folder):
        self.db = folder / "cache.db"
        assert self.db.exists() and not self.db.with_name("cache.db-wal").exists()
        self.observed = []
        self.hypothetical = False

    def connect(self):
        return sqlite3.connect(self.db.as_uri() + "?mode=ro&immutable=1", uri=True)

    def write(self, stage, key, data):
        if self.hypothetical:
            assert stage == "stage4_sealed"
            return
        assert self.read(stage, key)["data"] == data
        self.observed.append(stage)

    def put_cache(self, *args):
        raise RuntimeError("Unexpected cache write")


class NoNetwork:
    def stream(self, *args):
        raise RuntimeError("Missing cached response")


class Replay:
    def __init__(self, receipt, archive, model):
        self.rec = receipt
        self.config = SV.MODELS[model]
        self.ledger = archive
        self.model = SV.Model(archive, self.config, NoNetwork())
        self.calls = self.model.calls

    async def ask(self, stage, instruction, payload):
        r = self.rec
        assert r["stage"] == stage and r["error"] is None and not r["local_cache_hit"]
        assert r["request"] == digest([asdict(self.config), stage, instruction, payload])
        raw = await self.model.ask(stage, instruction, payload)
        call, = self.calls
        assert call["cached"] and call["key"] == r["wire_key"] and raw == r["value"]
        assert call["usage"] == r["usage"] and call["server_model"] == r["server_model"]
        assert call["system_fingerprint"] == r["fingerprint"]
        self.raw = raw
        return raw


async def check(folder, db, model, arm, stage, case, saved, *, e10):
    rec = json.loads((folder / "calls" / f"00-{stage}.json").read_bytes())
    archive = Archive(db)
    client = Replay(rec, archive, model)
    result = error = reason = None
    try:
        result = await dev.invoke(dev.Request(client, arm, None), stage, case)
    except ValueError as exc:
        error, reason = type(exc).__name__, str(exc)
        if error == "ValidationError":
            issue, = exc.errors()
            reason = issue["msg"]
        else:
            assert reason == GATE
    raw = client.raw
    diagnosis = raw.get("diagnosis", raw)
    assert result == saved["diagnosis"]
    assert saved["error"] == (error if e10 else reason)
    expected = ["stage3_walker", "stage4_sealed"] if result and stage == "structured" else []
    assert archive.observed == expected
    if e10:
        assert rec["request"] == saved["request"] and digest(case) == saved["case_sha"]
        assert saved["tokens"] == rec["usage"]["total_tokens"]
        assert saved["action"] == (result["decision"] if result else "ERROR")
        assert saved["answer_last"] == (list(diagnosis).index("answer") > list(diagnosis).index("explanation"))
        with closing(archive.connect()) as conn:
            assert conn.execute("SELECT count(*) FROM stage").fetchone()[0] == len(expected)
    else:
        assert rec["request"] == saved["calls"][0]["request"] and digest(case) == saved["input_sha"]
        assert saved["checklist"] == (raw if result else None)
    if reason == GATE:
        parsed = Checklist.model_validate(raw)
        assert parsed.diagnosis.decision == "ANSWER"
        bad = {i.status for i in parsed.requirements} - {"SUPPORTED"}
        assert len(bad) == 1
        reason = bad.pop()
        # Only for rejected drafts. No change to the gate. Test the remaining citation check.
        archive.hypothetical = True
        archive.seal("shadow", case, stage, parsed.diagnosis)
    return reason or result["decision"], diagnosis


async def main():
    assert dev.identity() == "421fb2216b9eb834d90e6f7504d5963279f5c10a34870e2003ea5420e4145df5"
    assert SV.identity() == "25daa25d2f9601c179470c731288bed62b64dc32e23148807d34036766790ac4"
    root = ROOT / "runs/structured_repair_dev" / dev.identity() / "e10"
    records = (root / "records.jsonl").read_bytes()
    assert sha256(records).hexdigest() == "00adbb51b2331ccd72be73dbba601cc09cb348ac7389af7a0390866abf5ed33d"
    panel = {(i,v,s): (c,a,p) for i,v,s,c,a,p in dev.source("e10")}
    plan = {(m,t,i,v,s,a) for m in SV.MODELS for t in SV.ROUNDS for i,v,s in panel for a in "AB"}
    rows = {}
    arm_a = {}
    for line in records.splitlines():
        r = json.loads(line)
        key = tuple(r[k] for k in ("model", "rep", "family", "variant", "stage", "arm"))
        plan.remove(key)
        m,t,i,v,s,a = key
        c, aliases, proof = panel[i,v,s]
        folder = root / m / f"round-{t}" / str(i) / s / v / a
        outcome, d = await check(folder, folder, m, a, s, c, r, e10=True)
        required = [f"P{j}.S1" for j in proof] + [c.sentences[-1].id]
        citation = set(required) <= set(d["citations"])
        _, proxy = dev.evaluate(r["diagnosis"], aliases, required)
        assert r["effective_alias_citation_proxy"] == (v == "effective" and proxy)
        _, raw_proxy = dev.evaluate(d, aliases, required) if d.get("answer") else (None, False)
        rows[key] = outcome, citation if v == "effective" else None, raw_proxy if v == "effective" else None
        if v == "effective" and a == "A":
            arm_a[m,t,i,s] = d
    assert not plan and len(rows) == 288
    for v in ("effective", "missing", "ineffective"):
        for s in ("structured", "answerer") if v == "effective" else ("structured",):
            for m in SV.MODELS:
                for a in "AB":
                    selected = [x for (mm,_,_,vv,ss,aa),x in rows.items() if (m,v,s,a) == (mm,vv,ss,aa)]
                    print(v, s, m, a, dict(Counter(x[0] for x in selected)))
                    if v == "effective":
                        gated = [(c,p) for x,c,p in selected if x in {"CONTRADICTED","UNKNOWN"}]
                        print("  observed proxy / gate rejected / rejected with proof / rejected with proxy",
                              sum(p and x=="ANSWER" for x,_,p in selected), len(gated),
                              sum(c for c,p in gated), sum(p for c,p in gated))
    blocked = [(k,x) for k,x in rows.items() if x[0] in ("CONTRADICTED","UNKNOWN")]
    print("Blocked by family, variant, status, proof IDs, raw proxy",
          Counter((k[2],k[3],o,c,p) for k,(o,c,p) in blocked))
    print("New insufficient answers", [k for k,_ in blocked if k[3] != "effective"])
    for a in "AB":
        for status in ("CONTRADICTED","UNKNOWN"):
            group = [(k,c,p) for k,(x,c,p) in blocked if k[-1]==a and x==status]
            print(a, status, "added effective responses / proof / raw proxy / added insufficient answers",
                  sum(k[3]=="effective" for k,c,p in group),
                  sum(bool(c) for k,c,p in group), sum(bool(p) for k,c,p in group),
                  sum(k[3]!="effective" for k,c,p in group))
    if "--inspect-a" in sys.argv:
        for (m,t,i,s),d in sorted(arm_a.items()):
            print(m,t,i,s,d["answer"],d["citations"])
    for m in SV.MODELS:
        for a in "AB":
            matches = Counter()
            for t in SV.ROUNDS:
                for i in range(6):
                    pair = [rows[m,t,i,"effective",s,a] for s in ("structured","answerer")]
                    matches[tuple((o if o != "ANSWER" else "proxy" if p else "nonproxy") for o,_,p in pair)] += 1
            print("Structured→Answerer", m,a, matches)
    for m in SV.MODELS:
        counts = Counter()
        for t in SV.ROUNDS:
            group = ROOT / "runs/structured_verify_dev" / SV.identity() / m / f"round-{t}"
            for i, enough, case, proof in SV.preflight():
                folder = group / case.case_id / "A"
                saved = json.loads((folder / "result.json").read_bytes())
                x,d = await check(folder, group/"ledger-A", m, "A", "structured", case, saved, e10=False)
                counts[enough, x] += 1
                if x in {"CONTRADICTED", "UNKNOWN"}:
                    print("E0 blocked", m,t,i,case.case_id,enough,x, set(proof)<=set(d["citations"]) if enough else "n/a")
        assert counts.total() == 72
        print("E0", m, counts)


if __name__ == "__main__":
    asyncio.run(main())
