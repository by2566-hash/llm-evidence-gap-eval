"""Run one explicitly selected blind case. Logs contain provider usage on success and failure."""

import argparse
import asyncio
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from . import model as model_mod
from .contracts import BlindCase, canonical, digest
from .flash_pilot import BudgetTransport
from .model import Config, Model
from .pipeline import METHODS, VERSION, Runner
from .storage import Ledger


def by_id(path, key):
    found = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["case_id"] == key:
                found.append(row)
    if len(found) != 1:
        raise ValueError("expected exactly one matching case ID")
    return found[0]


async def main(args, *, transport=None):
    oracle_id = getattr(args, "oracle_option_id", None)
    if oracle_id is not None and (not args.pool or args.without_gap):
        raise ValueError("oracle repair requires --pool and excludes --without-gap")
    selection_only = getattr(args, "selection_only", False)
    if selection_only and (not args.pool or oracle_id is not None):
        raise ValueError("selection-only requires a selector pool")
    budget_db = getattr(args, "budget_db", None)
    max_usd = getattr(args, "max_usd", None)
    if (budget_db is None) != (max_usd is None):
        raise ValueError("--budget-db and --max-usd must be provided together")
    if max_usd is not None and max_usd <= 0:
        raise ValueError("--max-usd must be positive")
    store = Ledger(args.out)
    cfg = Config(
        model=args.model,
        base_url=args.base_url,
        release_tag=args.release,
        key_env=args.key_env,
        thinking=False if args.deepseek_settings else None,
        max_tokens=args.max_tokens,
    )
    if transport is None and budget_db is not None:
        transport = BudgetTransport(
            budget_db,
            model_mod.HTTPTransport(),
            cap_nanodollars=int(round(max_usd * 1_000_000_000)),
            expected_config=cfg,
            max_concurrency=getattr(args, "max_concurrency", None),
        )
    model = Model(store, cfg, transport=transport)
    runner = Runner(model)
    case = BlindCase.model_validate(by_id(args.cases, args.case_id))
    methods = METHODS if args.method == "all" else (args.method,)
    profile = digest(
        dict(
            config=asdict(cfg),
            pipeline=VERSION,
            mode=args.mode,
            allow_edit=not args.revoke_only,
            reread=not args.no_reread,
        )
    )
    repair_mode = (
        "none" if not args.pool else ("oracle" if oracle_id is not None else "selector")
    )
    failed = False
    for method in methods:
        start, offset = time.monotonic(), len(model.calls)
        stage = "diagnosis"
        stages = {
            "diagnosis": {"status": "BLOCKED"},
            "selection": {
                "status": "BLOCKED" if repair_mode == "selector" else "NOT_REQUESTED"
            },
            "repair": {"status": "BLOCKED" if args.pool and not selection_only else "NOT_REQUESTED"},
        }
        record = dict(
            case_id=case.case_id,
            input_sha256=digest(case),
            method=method,
            profile=profile,
            allow_edit=not args.revoke_only,
            attempt=uuid.uuid4().hex,
            started_at_ns=time.time_ns(),
            stages=stages,
            repair_mode=repair_mode,
        )
        if repair_mode == "selector":
            record["with_gap"] = not args.without_gap
        elif repair_mode == "oracle":
            record["oracle_option_id"] = oracle_id
        try:
            run_id, diagnosis = await runner.run(
                case,
                method,
                mode=args.mode,
                allow_edit=not args.revoke_only,
                from_stage2=args.from_stage2,
                reread=not args.no_reread,
            )
            record.update(
                run_id=run_id,
                diagnosis=diagnosis.model_dump(mode="json"),
                telemetry=runner.telemetry[run_id],
            )
            stages["diagnosis"]["status"] = "VALID"
            if args.pool:
                stage = "selection" if repair_mode == "selector" else "repair"
                key, picked = await runner.select(
                    run_id,
                    case,
                    lambda: by_id(args.pool, case.case_id),
                    with_gap=not args.without_gap,
                    oracle_option_id=oracle_id,
                )
                committed = store.read("stage5_repair", key)["data"]
                record.update(selection_key=key, pool_sha256=committed["pool_sha256"])
                if repair_mode == "selector":
                    record["selection"] = picked
                    stages["selection"]["status"] = "VALID"
                if not selection_only:
                    stage = "repair"
                    answer = await runner.answer_selected(case, key)
                    record["repair"] = answer.model_dump(mode="json")
                    stages["repair"]["status"] = "VALID"
            record["attempt_status"] = "VALID"
        except Exception as e:
            failed = True
            if isinstance(e, BaseExceptionGroup):
                while isinstance(e, BaseExceptionGroup):
                    e = e.exceptions[0]
            error = {"error_type": type(e).__name__, "error": str(e)}
            stages[stage] = {"status": "ERROR", **error}
            record.update(attempt_status="ERROR", error_stage=stage, **error)
        finally:
            record.update(
                status=stages["diagnosis"]["status"],
                elapsed_s=time.monotonic() - start,
                calls=model.calls[offset:],
            )
            target = args.out / "attempts"
            target.mkdir(exist_ok=True)
            tmp = target / (record["attempt"] + ".tmp")
            tmp.write_text(canonical(record) + "\n", encoding="utf-8")
            tmp.replace(tmp.with_suffix(".json"))
            store.export()
            print(canonical(record))
    return int(failed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--case-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=(*METHODS, "all"), default="all")
    p.add_argument("--mode", choices=("stream", "batch"), default="stream")
    p.add_argument("--from-stage2")
    p.add_argument("--revoke-only", action="store_true")
    p.add_argument("--no-reread", action="store_true")
    p.add_argument("--pool", type=Path)
    p.add_argument(
        "--oracle-option-id",
        help="Inject this adjudicated pool option after sealing and run the same fixed answerer.",
    )
    p.add_argument("--selection-only", action="store_true")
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
    p.add_argument("--max-concurrency", type=int, default=None)
    args = p.parse_args()
    if (args.budget_db is None) != (args.max_usd is None):
        p.error("--budget-db and --max-usd must be provided together")
    if args.max_usd is not None and args.max_usd <= 0:
        p.error("--max-usd must be positive")
    if args.from_stage2 and args.method != "combined":
        p.error("--from-stage2 requires --method combined")
    if args.oracle_option_id is not None and (not args.pool or args.without_gap):
        p.error("--oracle-option-id requires --pool and excludes --without-gap")
    raise SystemExit(asyncio.run(main(args)))
