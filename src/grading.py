"""Prepare private blind grading materials or obtain GPT-4o ratings for those materials."""

import argparse
import asyncio
from pathlib import Path

from .contracts import BlindCase, Diagnosis, Pool, canonical, digest
from .evaluation import read_jsonl
from .judge import Reference, rate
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
        materials[key] = (
            case,
            Diagnosis.model_validate(job["candidate"]).check(case),
            Reference.model_validate(reference["reference"]),
        )
    return materials


async def run(args):
    materials = prepare(
        read_jsonl(args.jobs),
        read_jsonl(args.cases),
        read_jsonl(args.pools),
        read_jsonl(args.references),
    )
    ledger = Ledger(args.cache_dir) if args.action == "rate" else None
    for key, (case, candidate, reference) in materials.items():
        if args.action == "rate":
            rating, calls = await rate(ledger, case, candidate, reference)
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
    args = parser.parse_args()
    if args.action == "rate" and args.cache_dir is None:
        parser.error("rate requires a judge --cache-dir")

    async def write():
        async for record in run(args):
            print(canonical(record), flush=True)

    asyncio.run(write())


if __name__ == "__main__":
    main()
