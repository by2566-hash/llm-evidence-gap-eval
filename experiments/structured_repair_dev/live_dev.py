"""No network unless --live and an explicit aggregate cap are both supplied."""

import argparse
import asyncio
from collections import Counter, defaultdict
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import socket
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "structured_verify_dev"))
import run as sv

sys.path.insert(0, str(HERE.parent / "compact_logic_dev"))
import challenges as cl
from src.contracts import canonical, digest, Diagnosis
from src.pipeline import Runner, typed, RULE
from repair_panel import FAMILIES, pairs

ORDER = json.loads((HERE.parent / "E10_ORDER_AUDIT_20261212.json").read_bytes())[
    "summary"
]["arm_specs"]
BASE = (
    "Reassess the question from the current evidence. "
    "For abstentions, copy every distinct citation ID from all of "
    "gap_detail.known_facts into top-level citations."
)
VERIFY = (
    " Check the proposed new spans against the exact subject, relation, direction and scope. "
    "Check equivalent support anywhere in the evidence. Before abstaining, ensure the claimed gap remains unresolved. "
    "Align the returned answer and citations with that conclusion. Treat any prior hypothesis as fallible, never as evidence."
)
NUM = {"e10": 288, "e13": 324}


def identity():
    files = [HERE / n for n in ("live_dev.py", "repair_panel.py", "PROTOCOL.md")]
    files.extend(
        [
            HERE.parent / "compact_logic_dev/challenges.py",
            HERE.parent / "E10_ORDER_AUDIT_20261212.json",
        ]
    )
    return digest([sv.identity(), [sha256(f.read_bytes()).hexdigest() for f in files]])


def edit(stage, arm, instruction, payload, gap):
    """Only manipulate the specified inputs; leave typed validators unchanged."""
    if arm in ("A", "B"):
        spec = ORDER[stage]
        assert sha256(instruction.encode()).hexdigest() == spec["baseline_sha256"]
        if arm == "B":
            before, tail = instruction.rsplit(RULE, 1)
            schema = json.loads(tail)
            node = schema if stage == "answerer" else schema["$defs"]["Diagnosis"]
            assert node["required"] == spec["required_A"]
            node["required"] = spec["required_B"]
            instruction = before + RULE + canonical(schema)
            assert (
                sha256(instruction.encode()).hexdigest()
                == spec["answer_last_required_sha256"]
            )
    elif arm == "P":
        # Permute only the array. Never change IDs, words, prompt or the reference.
        spans = payload["sentences"]
        payload = {**payload, "sentences": spans[-1:] + spans[:-1]}
    elif arm in ("V", "G"):
        assert instruction.startswith(BASE)
        instruction = BASE + VERIFY + instruction[len(BASE) :]
        payload = {**payload, "new_span_ids": [payload["sentences"][-1]["id"]]}
        if arm == "G":
            assert gap
            payload["prior_hypothesis"] = gap
    else:
        raise ValueError(arm)
    return instruction, payload


class Request:
    def __init__(self, client, arm, gap):
        self.client, self.arm, self.gap = client, arm, gap
        self.ledger, self.calls, self.config = (
            client.ledger,
            client.calls,
            client.config,
        )

    async def ask(self, stage, instruction, payload):
        instruction, payload = edit(stage, self.arm, instruction, payload, self.gap)
        return await self.client.ask(stage, instruction, payload)


async def invoke(client, stage, case):
    if stage == "structured":
        _, d = await Runner(client).run(
            case, "structured", allow_edit=False, reread=False
        )
    else:
        d = await typed(client, "answerer", BASE, case.visible(), Diagnosis)
        d.check(case)
    return d.model_dump(mode="json")


def order(client, stage):
    meta = client.calls[0]
    if not meta.get("wire_key"):
        return None
    text = client.ledger.cached(meta["wire_key"])["text"]
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if stage == "structured" and isinstance(obj, dict):
        obj = obj.get("diagnosis")
    if not isinstance(obj, dict) or not {"answer", "explanation"} <= obj.keys():
        return None
    return list(obj).index("answer") > list(obj).index("explanation")


def evaluate(d, answer, proof):
    if d is None:
        return "ERROR", False
    if d["decision"] != "ANSWER":
        return d["decision"], False
    aliases = {a.casefold().strip() for a in answer}
    return "ANSWER", d["answer"].casefold().strip() in aliases and set(proof) <= set(
        d["citations"]
    )


def source(study):
    if study == "e10":
        for i, v, c, _, _ in cl.panel():
            f = cl.TASKS[i]
            for stage in (
                ["structured", "answerer"] if v == "effective" else ["structured"]
            ):
                yield i, v, stage, c, f.answers, f.proof
    else:
        for i, base, pos, neg in pairs():
            f = FAMILIES[i]
            for v, c in [("missing", base), ("effective", pos), ("ineffective", neg)]:
                yield (
                    i,
                    v,
                    "structured" if v == "missing" else "answerer",
                    c,
                    (f.answer,),
                    f.proof,
                )


async def trial(out, study, model, rep, unit, arm, transport, gap=None):
    i, v, stage, c, aliases, proof = unit
    prefix = out / study / model / f"round-{rep}" / str(i) / stage / v / arm
    ledger = sv.Ledger(prefix)
    client = sv.Journal(ledger, sv.MODELS[model], transport, prefix / "calls")
    d = error = None
    try:
        d = await invoke(Request(client, arm, gap), stage, c)
    except ValueError as e:
        if len(client.calls) != 1:
            raise
        error = type(e).__name__
    assert len(client.calls) == 1
    call = client.calls[0]
    if call["local_cache_hit"]:
        raise RuntimeError("Unexpected cross-trial cache hit")
    refs = [f"P{n}.S1" for n in proof] + [c.sentences[-1].id]
    action, proxy = evaluate(d, aliases, refs)
    row = dict(
        study=study,
        model=model,
        rep=rep,
        family=i,
        stage=stage,
        variant=v,
        arm=arm,
        case_sha=digest(c),
        action=action,
        error=error,
        diagnosis=d,
        answer_last=order(client, stage),
        effective_alias_citation_proxy=v == "effective" and proxy,
        request=call["request"],
        tokens=call["usage"]["total_tokens"],
        policy_tokens=call["usage"]["total_tokens"],
        reused=False,
        gap_supplied=bool(gap),
    )
    return row


async def collect(out, study, transports, models, rounds):
    rows = []
    for rep in rounds:
        rng = random.Random(15501 + rep)
        units = list(source(study))
        rng.shuffle(units)
        # Missing contexts first, so neither of the two added spans can affect the sealed gap.
        if study == "e13":
            units.sort(key=lambda x: x[1] != "missing")
        gaps = {}
        for unit in units:
            i, v, stage, *_ = unit
            for model in rng.sample(list(models), len(models)):
                arms = (
                    ["A", "B"]
                    if study == "e10"
                    else (["A"] if stage == "structured" else ["A", "P", "V", "G"])
                )
                gap = gaps.get((i, model))
                reuse = study == "e13" and stage == "answerer" and not gap
                if reuse:
                    arms.remove("G")
                batch = {}
                for a in rng.sample(arms, len(arms)):
                    row = await trial(
                        out,
                        study,
                        model,
                        rep,
                        unit,
                        a,
                        transports[model],
                        gap if a == "G" else None,
                    )
                    batch[a] = row
                    if stage == "structured" and study == "e13":
                        detail = (row["diagnosis"] or {}).get("gap_detail")
                        gaps[i, model] = detail["missing_relation"] if detail else None
                if reuse:
                    batch["G"] = {**batch["V"], "arm": "G", "tokens": 0, "reused": True}
                rows.extend(batch.values())
    assert len(rows) == NUM[study] * len(models) * len(rounds) // 6
    return rows


def summarize(rows):
    groups = defaultdict(Counter)
    paired = defaultdict(dict)
    proxy = "effective_alias_citation_proxy"
    for r in rows:
        stage, arm = r["stage"], r["arm"]
        label = f"{r['model']}/{stage}/{r['variant']}"
        ok = r["variant"] == "effective"
        paired[label, r["family"], r["rep"]][arm] = r
        groups[label + "/" + arm].update(
            planned=1,
            requests=int(not r["reused"]),
            tokens=r["tokens"],
            policy_tokens=r["policy_tokens"],
            gap_input=int(r["gap_supplied"]),
            valid_order=int(r["answer_last"] is not None),
            answer_after_explanation=int(r["answer_last"] is True),
            correct_action=int(r["action"] == ("ANSWER" if ok else "ABSTAIN")),
            error=int(r["action"] == "ERROR"),
            answer=int(r["action"] == "ANSWER"),
            alias_citation_proxy=int(r[proxy]),
        )
    diffs = defaultdict(Counter)
    family_net = defaultdict(Counter)
    for (label, fam, rep), batch in paired.items():
        for a, b in [("A", "B"), ("A", "P"), ("A", "V"), ("V", "G")]:
            if b not in batch:
                continue

            def score(r):
                return int(
                    r[proxy]
                    if r["variant"] == "effective"
                    else r["action"] == "ABSTAIN"
                )

            delta = score(batch[b]) - score(batch[a])
            family_net[label + "/" + b + "-" + a][fam] += delta
            diffs[label + "/" + b + "-" + a].update(
                pairs=1,
                rescued=int(delta > 0),
                harmed=int(delta < 0),
                net=delta,
                reused=int(batch[b]["reused"]),
                errors_either=int("ERROR" in [batch[a]["action"], batch[b]["action"]]),
            )
    return dict(
        groups=dict(groups),
        paired_proxy=dict(diffs),
        family_net_proxy={k: dict(v) for k, v in family_net.items()},
        leave_one_family_out_net_proxy={
            k: {f: sum(v.values()) - x for f, x in v.items()}
            for k, v in family_net.items()
        },
        semantic_metrics="pending independent ratings",
    )


def reviews(rows):
    items = {
        digest(c): (c, aliases, proof)
        for _, _, _, c, aliases, proof in source(rows[0]["study"])
    }
    jobs = {}
    for r in rows:
        if not r["diagnosis"]:
            continue
        c, aliases, proof = items[r["case_sha"]]
        valid = r["variant"] == "effective"
        alias = digest([c.visible(), r["diagnosis"]])
        r["review_id"] = alias
        jobs[alias] = dict(
            review_id=alias,
            visible=c.visible(),
            candidate=r["diagnosis"],
            expected="ANSWER" if valid else "ABSTAIN",
            answers=list(aliases) if valid else [],
            reference_path=[f"P{n}.S1" for n in proof] + [c.sentences[-1].id]
            if valid
            else [],
        )
    return [jobs[k] for k in sorted(jobs)]


async def execute(
    out, key, studies, cap, upstream, models=("pro", "flash"), rounds=(1, 2, 3)
):
    out.mkdir(parents=True, exist_ok=True)
    db = out / "budget.sqlite3"
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sv.get_budget(db)[1] or next(out.rglob("*.pending"), None):
            raise RuntimeError(
                "Reconcile outstanding reservation or receipt before resume"
            )
        transports = {
            m: sv.BudgetTransport(
                db,
                sv.CompleteStream(upstream),
                cap_nanodollars=int(cap * 10**9),
                pricing=sv.PRICES,
                expected_config=sv.MODELS[m],
                max_concurrency=1,
            )
            for m in models
        }
        for study in studies:
            rows = await collect(out, study, transports, models, rounds)
            blinded = reviews(rows)
            summary = summarize(rows)
            for file, records in [("records", rows), ("reviews", blinded)]:
                sv.write(
                    out / study / (file + ".jsonl"),
                    "".join(canonical(r) + "\n" for r in records),
                )
            used, held = sv.get_budget(db)
            if held or next(out.rglob("*.pending"), None):
                raise RuntimeError("Incomplete billing")
            summary.update(
                protocol=key,
                study=study,
                requests=sum(not r["reused"] for r in rows),
                shared_budget_so_far_usd=used / 1e9,
                review_requests=len(blinded),
            )
            sv.write(out / study / "summary.json", json.dumps(summary, indent=2))
        return dict(
            protocol=key,
            done=studies,
            shared_usd=sv.get_budget(db)[0] / 1e9,
            output=str(out),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-usd", type=Decimal)
    p.add_argument("--study", choices=["both", "e10", "e13"], default="both")
    args = p.parse_args()
    if not __debug__:
        p.error("Run without -O")
    if (
        args.live != (args.max_usd is not None)
        or args.live
        and (not args.max_usd.is_finite() or not 0 < args.max_usd <= 2)
    ):
        p.error("--live requires 0 < --max-usd <= 2 (shared, cumulative)")
    key = identity()
    if key != (HERE / "protocol.sha256").read_text().strip():
        raise SystemExit("Protocol mismatch")
    studies = list(NUM) if args.study == "both" else [args.study]
    assert len(list(source("e10"))) == 24 and len(list(source("e13"))) == 18
    for i, c, pos, neg in pairs():
        assert c.sentences == pos.sentences[:-1] == neg.sentences[:-1]
        assert pos.sentences[-1].id == neg.sentences[-1].id
    if not args.live:
        print(
            json.dumps(
                dict(protocol=key, planned={s: NUM[s] for s in studies}, live_calls=0)
            )
        )
        return
    socket.getaddrinfo("api.deepseek.com", 443, type=socket.SOCK_STREAM)
    sv.load_dotenv(sv.ROOT / ".env")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("Missing credential")
    out = sv.ROOT / "runs" / "structured_repair_dev" / key
    result = asyncio.run(execute(out, key, studies, args.max_usd, sv.HTTPTransport()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
