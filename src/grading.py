"""Prepare private blind grading materials or obtain GPT-4o ratings for those materials."""

import argparse
import asyncio
import re
from pathlib import Path

from . import model as model_mod
from .contracts import BlindCase, Diagnosis, Pool, canonical, digest
from .evaluation import read_jsonl
from .flash_pilot import BudgetTransport
from .judge import JUDGE, Reference, rate
from .pipeline import append_evidence
from .storage import Ledger


def index(rows, key):
    indexed = {}
    for row in rows:
        identity = key(row)
        if identity in indexed:
            raise ValueError(f"duplicate grading input: {identity}")
        indexed[identity] = row
    return indexed


def prepare(jobs, cases, pools, references):
    """Reference rows are adjudicated for (case_id, actual appended option or null)."""
    blind = index((BlindCase.model_validate(r) for r in cases), lambda c: c.case_id)
    choices = index((Pool.model_validate(r) for r in pools), lambda p: p.case_id)
    rubrics = index(references, lambda r: (r["case_id"], r["option_id"]))
    materials = {}
    for key, job in index(jobs, lambda j: j["key"]).items():
        case = blind[job["case_id"]]
        option = job["option_id"]
        if job.get("run_id") and key != digest(
            [job["run_id"], case.case_id, job["stage"], option, job["candidate"]]
        ):
            raise ValueError("grading job does not match its recorded candidate")
        if job.get("input_sha256") and job["input_sha256"] != digest(case):
            raise ValueError("blind case changed since the run")
        if job["stage"] == "repair" and option is not None:
            pool = choices[case.case_id]
            if job.get("pool_sha256") and job["pool_sha256"] != digest(pool):
                raise ValueError("option pool changed since the run")
            chosen = next((c for c in pool.options if c.id == option), None)
            if chosen is None:
                raise ValueError("option missing from the original case pool")
            case = append_evidence(case, chosen.text)
        elif job["stage"] != "diagnosis" or option is not None:
            raise ValueError("invalid grading stage or unexpected option")
        reference = rubrics.get((case.case_id, option))
        if reference is None:
            raise ValueError(
                f"missing adjudicated reference for case {case.case_id}, option {option}"
            )
        ref_obj = Reference.model_validate(reference["reference"])
        if ref_obj.expected_action == "ANSWER" and (
            not ref_obj.acceptable_answers
            or any(not a.strip() for a in ref_obj.acceptable_answers)
        ):
            raise ValueError(
                f"ANSWER reference for case {case.case_id}, option {option} requires non-empty non-blank acceptable_answers"
            )
        if ref_obj.expected_action == "ABSTAIN" and (
            not ref_obj.missing_requirements
            or any(not m.strip() for m in ref_obj.missing_requirements)
        ):
            raise ValueError(
                f"ABSTAIN reference for case {case.case_id}, option {option} requires non-empty non-blank missing_requirements"
            )
        valid_spans = {s.id for s in case.sentences}
        cited_rubric_spans = re.findall(
            r"\b(P\d+\.S\d+)\b", ref_obj.evidence_rubric
        )
        bracketed = re.findall(r"\[(P[1-9]\d*\.S[1-9]\d*)\]", ref_obj.evidence_rubric)
        if job["stage"] == "repair" and bracketed != cited_rubric_spans:
            raise ValueError("every rubric span ID must be bracketed as [Px.Sy]")
        missing_rubric_spans = sorted(set(cited_rubric_spans) - valid_spans)
        if missing_rubric_spans:
            raise ValueError(
                f"evidence_rubric references span(s) {missing_rubric_spans} absent from runtime case {case.case_id} (option {option})"
            )
        if (
            job["stage"] == "repair"
            and option is not None
            and ref_obj.expected_action == "ANSWER"
        ):
            base_max_para = max(
                int(s.id.split(".")[0][1:]) for s in blind[job["case_id"]].sentences
            )
            appended_prefix = f"P{base_max_para + 1}."
            if not any(sid.startswith(appended_prefix) for sid in cited_rubric_spans):
                raise ValueError(
                    f"positive repair evidence_rubric for case {case.case_id} (option {option}) "
                    f"must explicitly cite appended paragraph {appended_prefix}S* "
                    f"(found {cited_rubric_spans}); remap permuted variant span IDs via variant_span_map.csv before grading"
                )
        if job["stage"] == "repair" and (
            not bracketed or set(ref_obj.span_quotes) != set(bracketed)
        ):
            raise ValueError("repair requires a source quote for every bracketed rubric citation")
        texts = case.texts()
        expected_quoted = bracketed if job["stage"] == "repair" else cited_rubric_spans
        for sid, quote in ref_obj.span_quotes.items():
            if sid not in expected_quoted or not quote.strip() or quote not in texts[sid]:
                raise ValueError(f"rubric quote mismatch for {case.case_id} [{sid}]")
            if job["stage"] == "repair" and sum(quote in text for text in texts.values()) != 1:
                raise ValueError(f"ambiguous repair rubric quote for [{sid}]")
        materials[key] = (
            case,
            Diagnosis.model_validate(job["candidate"]).check(case),
            ref_obj,
        )
    return materials


async def run(args):
    budget_db = getattr(args, "budget_db", None)
    max_usd = getattr(args, "max_usd", None)
    if args.action == "rate" and (budget_db is None or max_usd is None):
        raise ValueError("rate requires both --budget-db and --max-usd")
    if (budget_db is None) != (max_usd is None):
        raise ValueError("--budget-db and --max-usd must be provided together")
    if max_usd is not None and max_usd <= 0:
        raise ValueError("--max-usd must be positive")
    materials = prepare(
        read_jsonl(args.jobs),
        read_jsonl(args.cases),
        read_jsonl(args.pools),
        read_jsonl(args.references),
    )
    ledger = Ledger(args.cache_dir) if args.action == "rate" else None
    transport = None
    if args.action == "rate" and budget_db is not None:
        transport = BudgetTransport(
            budget_db,
            model_mod.HTTPTransport(),
            cap_nanodollars=int(round(max_usd * 1_000_000_000)),
            expected_config=JUDGE,
        )
    for key, (case, candidate, reference) in materials.items():
        if args.action == "rate":
            rating, calls = await rate(
                ledger, case, candidate, reference, transport=transport
            )
            yield {
                "key": key,
                "rating": rating.model_dump(mode="json"),
                "judge_calls": calls,
            }
        else:
            yield {
                "key": key,
                **case.visible(),
                "candidate": candidate.model_dump(mode="json"),
                "reference": reference.model_dump(mode="json"),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("inspect", "rate"), help="only rate calls the judge"
    )
    for name in ("jobs", "cases", "pools", "references"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--cache-dir", type=Path, help="judge cache for the rate action"
    )
    parser.add_argument("--budget-db", type=Path)
    parser.add_argument("--max-usd", type=float)
    args = parser.parse_args()
    if args.action == "rate" and args.cache_dir is None:
        parser.error("rate requires a judge --cache-dir")
    if args.action == "rate" and (args.budget_db is None or args.max_usd is None):
        parser.error("rate requires both --budget-db and --max-usd")
    if (args.budget_db is None) != (args.max_usd is None):
        parser.error("--budget-db and --max-usd must be provided together")
    if args.max_usd is not None and args.max_usd <= 0:
        parser.error("--max-usd must be positive")

    async def write():
        async for record in run(args):
            print(canonical(record), flush=True)

    asyncio.run(write())


if __name__ == "__main__":
    main()
