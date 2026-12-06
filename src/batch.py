"""Crash-resumable multi-case batch runner with hard budget & stop-loss guardrails."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import time
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

from . import cli
from .contracts import canonical, digest
from .flash_pilot import CONTEXT_LIMIT, INPUT_RATE, MODEL_PRICING, OUTPUT_RATE
from .model import Config
from .pipeline import METHODS, VERSION


def load_case_ids(cases_path: Path, raw_ids: str | None, ids_file: Path | None) -> list[str]:
    all_ids = [
        json.loads(line)["case_id"]
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if raw_ids is None and ids_file is None:
        return all_ids
    requested: list[str] = []
    if raw_ids:
        requested.extend(x.strip() for x in raw_ids.split(",") if x.strip())
    if ids_file:
        requested.extend(
            x.strip() for x in ids_file.read_text(encoding="utf-8").splitlines() if x.strip()
        )
    valid = set(all_ids)
    missing = [cid for cid in requested if cid not in valid]
    if missing:
        raise ValueError(f"unknown case IDs: {missing[:5]}")
    return list(dict.fromkeys(requested))


def completed_keys(out_dir: Path, *, skip_errored: bool = False, repair_ids: set[str] | None = None) -> set[tuple]:
    done: set[tuple] = set()
    attempts_dir = out_dir / "attempts"
    if not attempts_dir.exists():
        return done
    statuses = {"VALID", "ERROR"} if skip_errored else {"VALID"}
    for path in sorted(attempts_dir.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if (rec.get("repair_mode") == "selector"
                and rec.get("stages", {}).get("repair", {}).get("status") == "NOT_REQUESTED"
                and (repair_ids is None or rec.get("case_id") in repair_ids)):
            continue
        if rec.get("attempt_status") in statuses:
            done.add(
                (
                    rec.get("case_id"),
                    rec.get("method"),
                    rec.get("profile"),
                    rec.get("repair_mode", "none"),
                    rec.get("with_gap"),
                )
            )
    return done


def inspect_budget(
    budget_db: Path | None, max_tokens: int, model: str = "deepseek-flash"
) -> tuple[float, int, float]:
    if budget_db is None or not budget_db.exists():
        return 0.0, 0, 0.0
    if model in MODEL_PRICING:
        inp_rate, out_rate, ctx_limit = MODEL_PRICING[model]
    else:
        inp_rate, out_rate, ctx_limit = INPUT_RATE, OUTPUT_RATE, CONTEXT_LIMIT
    ceiling = ctx_limit * inp_rate + max_tokens * out_rate
    conn = sqlite3.connect(f"file:{budget_db}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT amount FROM reservations").fetchall()
    finally:
        conn.close()
    total_usd = sum(r[0] for r in rows) / 1_000_000_000
    unsettled = sum(1 for r in rows if r[0] == ceiling)
    actual_settled_usd = sum(r[0] for r in rows if r[0] != ceiling) / 1_000_000_000
    return round(total_usd, 6), unsettled, round(actual_settled_usd, 6)


def build_profile(args: Namespace) -> str:
    cfg = Config(
        model=args.model,
        base_url=args.base_url,
        release_tag=args.release,
        key_env=args.key_env,
        thinking=False if args.deepseek_settings else None,
        max_tokens=args.max_tokens,
    )
    return digest(
        dict(
            config=asdict(cfg),
            pipeline=VERSION,
            mode=args.mode,
            allow_edit=not args.revoke_only,
            reread=not args.no_reread,
        )
    )


async def run_batch(args: Namespace, *, transport=None) -> dict:
    start = time.monotonic()
    case_ids = load_case_ids(args.cases, args.case_ids, args.case_ids_file)
    repair_file = getattr(args, "repair_ids_file", None)
    repair_ids = None
    if repair_file is not None:
        repair_ids = set(load_case_ids(args.cases, None, repair_file))
        if not args.pool or not repair_ids <= set(case_ids):
            raise ValueError("repair IDs require a pool and must belong to the selected cases")
    methods = (
        list(METHODS)
        if args.methods == "all"
        else [m.strip() for m in args.methods.split(",") if m.strip()]
    )
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unsupported method: {m}")

    args.out.mkdir(parents=True, exist_ok=True)
    profile = build_profile(args)
    repair_mode = "selector" if args.pool else "none"
    with_gap = (not args.without_gap) if args.pool else None
    skip_errored = bool(getattr(args, "skip_errored", False))
    done = (
        completed_keys(args.out, skip_errored=skip_errored, repair_ids=repair_ids)
        if args.skip_completed
        else set()
    )

    planned = len(case_ids) * len(methods)
    skipped = 0
    executed = 0
    valid = 0
    errors = 0
    consecutive_errors = 0
    aborted_reason: str | None = None

    for cid in case_ids:
        if aborted_reason is not None:
            break
        for method in methods:
            key = (cid, method, profile, repair_mode, with_gap)
            if key in done:
                skipped += 1
                continue
            cli_args = Namespace(
                cases=args.cases,
                case_id=cid,
                out=args.out,
                method=method,
                mode=args.mode,
                from_stage2=None,
                revoke_only=args.revoke_only,
                no_reread=args.no_reread,
                pool=args.pool,
                oracle_option_id=None,
                selection_only=repair_ids is not None and cid not in repair_ids,
                without_gap=args.without_gap,
                model=args.model,
                base_url=args.base_url,
                release=args.release,
                key_env=args.key_env,
                deepseek_settings=args.deepseek_settings,
                max_tokens=args.max_tokens,
                budget_db=args.budget_db,
                max_usd=args.max_usd,
                max_concurrency=getattr(args, "max_concurrency", 1),
            )
            rc = await cli.main(cli_args, transport=transport)
            executed += 1
            if rc == 0:
                valid += 1
                consecutive_errors = 0
                done.add(key)
            else:
                errors += 1
                consecutive_errors += 1
                if skip_errored:
                    done.add(key)

            budget_usd, unsettled, actual_settled_usd = inspect_budget(
                args.budget_db, args.max_tokens, args.model
            )
            if unsettled > 0:
                aborted_reason = f"stop_loss_unsettled_reservations:{unsettled}"
                break
            if args.max_usd is not None and budget_usd > args.max_usd:
                aborted_reason = f"stop_loss_budget_exceeded:{budget_usd}>{args.max_usd}"
                break
            if consecutive_errors >= args.max_consecutive_errors:
                aborted_reason = (
                    f"stop_loss_consecutive_errors:{consecutive_errors}"
                )
                break
            if executed >= args.min_attempts_for_rate and (
                errors / executed > args.max_error_rate
            ):
                aborted_reason = (
                    f"stop_loss_error_rate:{errors}/{executed}>{args.max_error_rate}"
                )
                break

    budget_usd, unsettled, actual_settled_usd = inspect_budget(
        args.budget_db, args.max_tokens, args.model
    )
    summary = {
        "planned": planned,
        "skipped": skipped,
        "executed": executed,
        "valid": valid,
        "errors": errors,
        "error_rate": round(errors / executed, 4) if executed else 0.0,
        "aborted_reason": aborted_reason,
        "budget_used_usd": budget_usd,
        "actual_settled_usd": actual_settled_usd,
        "unsettled_reservations": unsettled,
        "elapsed_s": round(time.monotonic() - start, 3),
        "profile": profile,
        "model": args.model,
        "methods": methods,
        "allow_edit": not args.revoke_only,
    }
    (args.out / "batch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(canonical(summary))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--case-ids", help="Comma-separated case IDs (default: all cases)")
    p.add_argument("--case-ids-file", type=Path)
    p.add_argument("--methods", default="all", help="all or comma-separated method names")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=("stream", "batch"), default="stream")
    p.add_argument("--revoke-only", action="store_true")
    p.add_argument("--no-reread", action="store_true")
    p.add_argument("--pool", type=Path)
    p.add_argument("--repair-ids-file", type=Path, help="Only these selected cases may run the fixed answerer.")
    p.add_argument("--without-gap", action="store_true")
    p.add_argument("--model", default="deepseek-flash")
    p.add_argument("--base-url", default="https://api.deepseek.com")
    p.add_argument("--release", default="DeepSeek-V4.1-Flash-1017")
    p.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    p.add_argument(
        "--deepseek-settings", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--budget-db", type=Path)
    p.add_argument("--max-usd", type=float)
    p.add_argument("--max-concurrency", type=int, default=1)
    p.add_argument("--skip-completed", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-errored", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-consecutive-errors", type=int, default=2)
    p.add_argument("--max-error-rate", type=float, default=0.20)
    p.add_argument("--min-attempts-for-rate", type=int, default=5)
    return p


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    if (parsed.budget_db is None) != (parsed.max_usd is None):
        raise SystemExit("--budget-db and --max-usd must be provided together")
    res = asyncio.run(run_batch(parsed))
    raise SystemExit(1 if res["aborted_reason"] or res["errors"] else 0)
