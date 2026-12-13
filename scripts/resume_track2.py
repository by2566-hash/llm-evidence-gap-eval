"""Continue this frozen Track 2 run from its recorded outcomes. No judge calls."""

import argparse
import asyncio
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/frozen_test_v4pro"
REVIEW = ROOT / "private/test_review_20261208"


def is_model_error(row):
    """Only accept recorded data/format errors. Budget/transport/storage errors stop."""
    if row.get("attempt_status") != "ERROR" or not row.get("calls"):
        return False
    stage = row.get("error_stage")
    if row.get("stages", {}).get(stage, {}).get("status") != "ERROR":
        return False
    kind = row.get("error_type")
    return kind in {"ValidationError", "JSONDecodeError"} or (
        kind == "ValueError" and row.get("error") in {
            "new abstention requires a three-part gap_detail",
            "invalid leaf or ungrounded quotation",
            "citation outside the current context",
            "invalid selection",
        }
    )


def verify_budget(db, cap, model):
    from src.batch import inspect_budget

    used, unsettled, _ = inspect_budget(db, 6000, model)
    if unsettled or used > cap:
        raise SystemExit(f"Budget hold: {db.name}, used={used}, unsettled={unsettled}")


def files(out):
    return set((out / "attempts").glob("*.json"))


def verify_attempts(paths):
    for path in paths:
        row = json.loads(path.read_bytes())
        if row.get("attempt_status") != "VALID" and not is_model_error(row):
            raise SystemExit(f"Unexpected attempt outcome; inspect {path}")


def resume_batch(argv):
    from src import batch

    args = batch.build_parser().parse_args(argv)
    before = files(args.out)
    verify_attempts(before)
    verify_budget(args.budget_db, args.max_usd, args.model)
    args.skip_errored = True
    # The frozen runner uses the same main arm for diagnosis and selection.
    # Keep every distinct prior batch summary before the runner replaces it.
    summary = args.out / "batch_summary.json"
    if summary.exists():
        data = summary.read_bytes()
        history = args.out / "batch_history"
        history.mkdir(exist_ok=True)
        prior = history / (hashlib.sha256(data).hexdigest() + ".json")
        if prior.exists():
            if prior.read_bytes() != data:
                raise SystemExit("Archived batch summary mismatch")
        else:
            prior.write_bytes(data)
        if json.loads(data).get("aborted_reason"):
            raise SystemExit(f"Previous stop-loss requires review: {summary}")
    result = asyncio.run(batch.run_batch(args))
    verify_budget(args.budget_db, args.max_usd, args.model)
    if result["aborted_reason"] or result["planned"] != result["executed"] + result["skipped"]:
        raise SystemExit(f"Batch incomplete: {summary}")
    added = files(args.out) - before
    if len(added) != result["executed"]:
        raise SystemExit(f"Attempt count mismatch: {summary}")
    verify_attempts(added)


def run_oracle(argv):
    # Forward the original flags to the unmodified single-case entry point.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-db", type=Path, required=True)
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--model", required=True)
    args, _ = parser.parse_known_args(argv)
    verify_budget(args.budget_db, args.max_usd, args.model)
    before = files(args.out)
    verify_attempts(before)
    rc = subprocess.run([sys.executable, "-m", "src.cli", *argv]).returncode
    added = files(args.out) - before
    verify_budget(args.budget_db, args.max_usd, args.model)
    if len(added) != 1:
        raise SystemExit("Oracle invocation did not produce exactly one attempt")
    row = json.loads(added.pop().read_bytes())
    if not ((rc == 0 and row["attempt_status"] == "VALID") or (rc == 1 and is_model_error(row))):
        raise SystemExit(f"Oracle task stopped: exit={rc}, attempt={row.get('attempt')}")


def audit(require_complete):
    """Count outcomes against exact task identities, including repair mode and profile."""
    from src import batch
    from src.pipeline import METHODS

    def ids(filename):
        return (OUT / filename).read_text().splitlines()

    all_ids = ids("test_all_case_ids.txt")
    inc = ids("test_incomplete_ids.txt")
    probes = ids("probe_case_ids.txt")
    oracle = dict(line.split("\t") for line in ids("approved_oracle.tsv"))
    if (len(set(all_ids)), len(set(inc)), len(set(probes))) != (48, 12, 6):
        raise SystemExit("Unexpected Track 2 plan size")
    if set(inc) != set(oracle) or set(inc) != set(ids("test_selector_repair_ids.txt")):
        raise SystemExit("Incomplete and recovery plans disagree")

    def tasks(cases, methods, mode, gap=None, edit=False):
        cfg = argparse.Namespace(model="deepseek-v4-pro", release="DeepSeek-V4-Pro",
            base_url="https://api.deepseek.com", key_env="DEEPSEEK_API_KEY", max_tokens=6000,
            mode="stream", deepseek_settings=True, revoke_only=not edit, no_reread=False)
        profile = batch.build_profile(cfg)
        return {(cid, m, profile, mode, gap, oracle[cid] if mode == "oracle" else None)
                for cid in cases for m in methods}

    plans = {
        "main_with_gap": tasks(all_ids, METHODS, "none") | tasks(inc, METHODS, "selector", True),
        "selector_without_gap": tasks(inc, ["combined"], "selector", False),
        "oracle_recovery": tasks(inc, METHODS, "oracle"),
        "probes_revoke_only": tasks(probes, ["certify_fixed", "combined"], "none"),
        "probes_allow_edit": tasks(probes, ["combined"], "none", edit=True),
    }
    missing = 0
    for arm, expected in plans.items():
        seen = set()
        counts = Counter()
        for path in files(OUT / "arms" / arm):
            row = json.loads(path.read_bytes())
            key = tuple(row.get(k) for k in ("case_id", "method", "profile", "repair_mode",
                                             "with_gap", "oracle_option_id"))
            if key not in expected or key in seen:
                raise SystemExit(f"Unexpected or duplicate frozen task: {path.name}")
            seen.add(key)
            mode = row["repair_mode"]
            stages = row["stages"]
            if row["attempt_status"] == "VALID":
                required = ["diagnosis"]
                if mode != "none":
                    required.append("repair")
                if mode == "selector":
                    required.append("selection")
                if not row.get("run_id") or any(stages[k]["status"] != "VALID" or not row.get(k) for k in required):
                    raise SystemExit(f"Incomplete VALID record: {path.name}")
                outcome = "valid"
            elif is_model_error(row):
                outcome = "blocked" if stages["repair"]["status"] == "BLOCKED" else "error"
            else:
                raise SystemExit(f"Review required: {path.name}")
            counts[outcome] += 1
        absent = len(expected - seen)
        missing += absent
        print(arm, f"planned={len(expected)} covered={len(seen)} valid={counts['valid']} "
                   f"error={counts['error']} blocked={counts['blocked']} missing={absent}")
    for filename, cap in (("budget.sqlite3", 8), ("probes_budget.sqlite3", 3)):
        db = OUT / filename
        if not db.is_file() and (filename == "budget.sqlite3" or
                any(files(OUT / "arms" / arm) for arm in plans if arm.startswith("probes"))):
            raise SystemExit(f"Missing budget ledger: {filename}")
        verify_budget(db, cap, "deepseek-v4-pro")
        _, held, settled = batch.inspect_budget(db, 6000, "deepseek-v4-pro")
        print(f"{filename}: settled=${settled:.6f} cap=${cap} unsettled={held}")
    if require_complete and missing:
        raise SystemExit(f"Track 2 incomplete: {missing} tasks still missing")


def launch():
    main = OUT / "arms/main_with_gap"
    if not (OUT / "budget.sqlite3").is_file() or not (main / "cache.db").is_file():
        raise SystemExit("Missing frozen main budget or cache")
    with (OUT / "resume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Run the original gates, plan, arm order, cache seeding, stop-losses and caps.
        env = dict(os.environ, TRACK2_RESUME_RECORDED="1", PYTHONDONTWRITEBYTECODE="1",
                   PROBES_MAX_USD="3.00", BLIND_ONLY="0", PREFLIGHT_ONLY="0")
        cmd = [str(ROOT / "scripts/run_frozen_test.sh"), str(OUT), "deepseek-v4-pro",
               "DeepSeek-V4-Pro", "8.00", "--manifest", "step2/preview_test/owner/frozen_manifest.json",
               "--approvals", str(REVIEW / "approvals.json"), "--oracle-tsv", str(REVIEW / "oracle.tsv")]
        env["PYTHONPATH"] = str(ROOT / ".venv-flash/lib/python3.13/site-packages") + os.pathsep + env.get("PYTHONPATH", "")
        audit_cmd = [sys.executable, "-m", "scripts.resume_track2", "audit"]
        subprocess.run(audit_cmd, cwd=ROOT, env=env, check=True)
        # Keep candidate answers out of the operator terminal during blind calibration.
        with subprocess.Popen(cmd, cwd=ROOT, env=env, pass_fds=(lock.fileno(),),
                              text=True, stdout=subprocess.PIPE) as process:
            for line in process.stdout:
                if line.startswith("{") and "attempt_status" in line:
                    continue
                print(line, end="", flush=True)
            if process.wait():
                raise SystemExit("Runner stopped; inspect its batch summary before continuing.")
        subprocess.run([*audit_cmd, "--complete"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        launch()
    elif sys.argv[1] == "audit":
        audit("--complete" in sys.argv[2:])
    elif sys.argv[1] == "oracle":
        run_oracle(sys.argv[2:])
    else:
        resume_batch(sys.argv[1:])
