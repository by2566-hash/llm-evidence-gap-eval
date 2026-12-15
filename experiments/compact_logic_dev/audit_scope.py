"""Read-only analysis. Print paired controls, historical flags, and any available CL plans."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import study_logic as s
import history_audit
from logic import Plan, evaluate
from scope_check import checked, mismatch
from test_logic import rate
from test_scope_check import mislabeled

HERE = Path(__file__).resolve().parent


def historical():
    src = history_audit.inspect()
    if src != json.loads((HERE / "gate_replay.json").read_bytes()):
        raise RuntimeError("Historical replay changed")
    base = s.sv.ROOT / "runs" / "structured_verify_dev" / src["source"]
    totals = Counter()
    flags = []
    for model in s.sv.MODELS:
        for family, full, case, _ in s.sv.preflight():
            for rep in s.sv.ROUNDS:
                unit = base / model / f"round-{rep}" / case.case_id / "A"
                draft = json.loads((unit / "calls/00-structured.json").read_bytes())[
                    "value"
                ]
                saved = json.loads((unit / "result.json").read_bytes())
                action = "ERROR" if saved["error"] else saved["diagnosis"]["decision"]
                totals["drafts"] += 1
                events = []
                for item in draft["requirements"]:
                    if item["status"] != "SUPPORTED":
                        continue
                    for ref in item["citations"]:
                        totals["supported_claim_citation_pairs"] += 1
                        finding = mismatch(
                            case.question, item["claim"], case.texts()[ref]
                        )
                        if finding:
                            events.append(
                                dict(
                                    ref=ref,
                                    claim=item["claim"],
                                    source=case.texts()[ref],
                                    reason=finding,
                                )
                            )
                if events:
                    totals["flagged_drafts"] += 1
                    totals["flagged_pairs"] += len(events)
                    flags.append(
                        dict(
                            model=model,
                            rep=rep,
                            family=family,
                            case=case.case_id,
                            sufficient=full,
                            action=action,
                            events=events,
                        )
                    )
    return dict(protocol=src["source"], summary=dict(totals), flags=flags)


def record(d):
    return dict(
        decision=d.decision, answer=d.answer, citations=d.citations, gaps=d.gaps
    )


def controlled():
    results = []
    for _, v, c, *_ in s.preflight()[:3]:
        for name, make in (("clean", rate), ("scope_mislabeled", mislabeled)):
            p = make(c)
            before, t = evaluate(p, c)
            after, t2 = checked(p, c)
            results.append(
                dict(
                    variant=v,
                    extraction=name,
                    before=record(before),
                    conflict=t["conflict"],
                    after=record(after),
                    removed=t2["source_scope_rejections"],
                )
            )
    return results


def compare(case, row, raw):
    if "diagnosis" not in row:
        return {"status": "prior_error"}
    p = Plan.model_validate(raw)
    d, _ = evaluate(p, case)
    if d.model_dump(mode="json") != row["diagnosis"]:
        raise RuntimeError("Frozen result disagrees with reconstructed diagnosis")
    try:
        other, t = checked(p, case)
    except ValueError as exc:
        return dict(status="new_error", before=record(d), error=str(exc))
    return dict(
        status="compared",
        before=record(d),
        after=record(other),
        removed=t["source_scope_rejections"],
    )


def compact():
    key = s.identity()
    if key != (HERE / "protocol.sha256").read_text().strip():
        raise RuntimeError("CL protocol changed")
    out = s.sv.ROOT / "runs" / "compact_logic_dev" / key
    records = []
    for m in s.sv.MODELS:
        for rep in s.sv.ROUNDS:
            for i, v, c, *_ in s.preflight():
                unit = out / m / f"round-{rep}" / c.case_id / "logic"
                meta = dict(model=m, rep=rep, case=c.case_id, family=i, variant=v)
                if not (unit / "result.json").exists():
                    records.append(dict(**meta, status="unavailable"))
                    continue
                row = json.loads((unit / "result.json").read_bytes())
                if (
                    row["protocol"] != key
                    or row["arm"] != "logic"
                    or any(row[k] != x for k, x in meta.items())
                ):
                    raise RuntimeError("Incorrect CL trial identity")
                receipt = json.loads(
                    (unit / "calls/00-compact_logic.json").read_bytes()
                )
                if receipt["request"] != row["calls"][0]["request"]:
                    raise RuntimeError("Incorrect CL plan receipt")
                records.append(dict(**meta, **compare(c, row, receipt["value"])))
    return dict(
        protocol=key,
        status_counts=dict(Counter(r["status"] for r in records)),
        rows=[r for r in records if r["status"] != "unavailable"],
    )


if __name__ == "__main__":
    files = [
        "audit_scope.py",
        "scope_check.py",
        "test_scope_check.py",
        "test_logic.py",
        "history_audit.py",
    ]
    print(
        json.dumps(
            dict(
                sources={
                    n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
                    for n in files
                },
                controls=controlled(),
                historical=historical(),
                compact=compact(),
            ),
            indent=2,
        )
    )
