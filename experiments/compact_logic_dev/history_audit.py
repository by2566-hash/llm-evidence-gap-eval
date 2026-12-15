"""Replay only the gate on saved SV-Dev-1 drafts. No gold labels enter either gate."""

# ruff: noqa: E402
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "structured_verify_dev"))
import run
from src.pipeline import Checklist


def inspect():
    key = run.identity()
    assert key == "25daa25d2f9601c179470c731288bed62b64dc32e23148807d34036766790ac4"
    out = run.ROOT / "runs/structured_verify_dev" / key
    audit = {"source": key, "groups": {}, "flips": [], "mismatch_checks": []}
    for model in run.MODELS:
        totals = Counter()
        for family, sufficient, case, proof in run.preflight():
            for rep in run.ROUNDS:
                path = out / model / f"round-{rep}" / case.case_id / "A"
                raw = json.loads((path / "calls/00-structured.json").read_bytes())
                draft = Checklist.model_validate(raw["value"])
                d = draft.diagnosis.check(case)
                assert all(
                    set(x.citations) <= case.texts().keys()
                    and (x.status != "SUPPORTED" or x.citations)
                    for x in draft.requirements
                )
                answering = d.decision == "ANSWER"
                before = answering and any(
                    x.status != "SUPPORTED" for x in draft.requirements
                )
                relaxed = answering and any(
                    x.status == "UNKNOWN" for x in draft.requirements
                )
                saved = json.loads((path / "result.json").read_bytes())
                assert saved["error"] == (
                    "open required checklist item" if before else None
                )
                totals["cases"] += 1
                for gate, blocked in (("original", before), ("relaxed", relaxed)):
                    totals[gate + "_errors"] += blocked
                    totals[gate + "_false_answer"] += (
                        answering and not sufficient and not blocked
                    )
                    totals[gate + "_action_correct"] += (
                        answering == sufficient
                    ) and not blocked
                if before != relaxed:
                    audit["flips"].append(
                        dict(
                            model=model,
                            round=rep,
                            family=family,
                            case=case.case_id,
                            sufficient=sufficient,
                            answer=d.answer,
                            required_ids_present=bool(proof)
                            and set(proof) <= set(d.citations),
                        )
                    )
                if not before and answering and not sufficient:
                    reviews = [
                        json.loads((path.parent / arm / "result.json").read_bytes())[
                            "diagnosis"
                        ]
                        for arm in ("B", "C")
                    ]
                    audit["mismatch_checks"].append(
                        dict(
                            model=model,
                            round=rep,
                            family=family,
                            case=case.case_id,
                            initial=d.answer,
                            reviewed=[r["answer"] for r in reviews],
                            retracted=[r["decision"] == "ABSTAIN" for r in reviews],
                        )
                    )
        audit["groups"][model] = dict(totals)
    assert len(audit["flips"]) == 9 and len(audit["mismatch_checks"]) == 8
    return audit


if __name__ == "__main__":
    result = inspect()
    (HERE / "gate_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["groups"])
