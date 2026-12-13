#!/usr/bin/env bash
# Frozen Test + Full-Doc Short Rule Probes Production Runner (Protocol step2.9)
# Usage:
#   ./scripts/run_frozen_test.sh [OUT_DIR] [MODEL] [RELEASE] [MAX_USD] \
#     [--approvals PATH] [--manifest PATH] [--oracle-tsv PATH] [--blind-only] [--preflight-only]
#
# Pre-flight Gates (ALWAYS enforced BEFORE the first paid API call):
#   1. Frozen input SHA-256 verification against frozen_manifest.json (fail closed on missing/mismatch).
#   2. C-approval manifest verification (--approvals / APPROVALS_JSON) via src.evaluation.human_decisions
#      & approved_families, including pre-validation that every ORACLE_TSV option belongs to that family's
#      C-approved effective_options.
#   3. To run pre-approval blind stages early, pass --blind-only explicitly (skips C-approval gate and
#      strictly forbids/skips Oracle recovery).
#
# Arm Isolation Guarantees (required by src.evaluation.arm_events, src.verification & src.probe_eval):
#   - arms/main_with_gap        : single profile, allow_edit=False, repair_mode in {none, selector(with_gap=True)}
#   - arms/selector_without_gap : single profile, allow_edit=False, repair_mode=selector(with_gap=False) ONLY
#   - arms/oracle_recovery      : single profile, allow_edit=False, repair_mode=oracle ONLY (C-approved only)
#   - arms/probes_revoke_only   : single profile, allow_edit=False ONLY
#   - arms/probes_allow_edit    : single profile, allow_edit=True ONLY
#   Each downstream arm seeds cache.db (not attempts/) from its upstream arm so sealed
#   diagnoses replay at $0 while keeping attempts/ strictly single-profile & single-setting.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PROBES_MAX_USD="${PROBES_MAX_USD:-3.00}"
FROZEN_MANIFEST="${FROZEN_MANIFEST:-step2/preview_test/owner/frozen_manifest.json}"
APPROVALS_JSON="${APPROVALS_JSON:-}"
ORACLE_TSV="${ORACLE_TSV:-}"
BLIND_ONLY="${BLIND_ONLY:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

POS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --blind-only)
      BLIND_ONLY=1
      shift
      ;;
    --preflight-only)
      PREFLIGHT_ONLY=1
      shift
      ;;
    --approvals)
      APPROVALS_JSON="${2:?--approvals requires a path}"
      shift 2
      ;;
    --manifest)
      FROZEN_MANIFEST="${2:?--manifest requires a path}"
      shift 2
      ;;
    --oracle-tsv)
      ORACLE_TSV="${2:?--oracle-tsv requires a path}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,23p' "$0"
      exit 0
      ;;
    -*)
      echo "ERROR: unknown flag $1" >&2
      exit 2
      ;;
    *)
      POS_ARGS+=("$1")
      shift
      ;;
  esac
done

OUT_DIR="${POS_ARGS[0]:-runs/frozen_test_v4pro}"
MODEL="${POS_ARGS[1]:-deepseek-v4-pro}"
RELEASE="${POS_ARGS[2]:-DeepSeek-V4-Pro}"
MAX_USD="${POS_ARGS[3]:-8.00}"

PY="python3"
BATCH_MODULE=src.batch
if [[ "${TRACK2_RESUME_RECORDED:-0}" == 1 ]]; then
  BATCH_MODULE=scripts.resume_track2
fi
export PYTHONPATH="${ROOT}/.venv-flash/lib/python3.13/site-packages${PYTHONPATH:+:$PYTHONPATH}"

TEST_CASES="step2/preview_test/blind/cases.jsonl"
TEST_POOLS="step2/preview_test/postseal/pools.jsonl"
TEST_KEY="step2/preview_test/owner/key.json"
PROBE_CASES="step2/preview_probes/blind/cases.jsonl"
PROBE_KEY="step2/preview_probes/owner/key.json"

echo "=== [Pre-flight Gate 1/2] Verifying Frozen Input SHA-256 Manifest ($FROZEN_MANIFEST) ==="
"$PY" - "$FROZEN_MANIFEST" "$TEST_CASES" "$TEST_POOLS" "$TEST_KEY" "$PROBE_CASES" "$PROBE_KEY" <<'PY'
import hashlib, json, sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
if not manifest_path.exists():
    raise SystemExit(f"ERROR: frozen manifest missing: {manifest_path}")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
files = manifest.get("files") or {}
expected_map = {
    "test_cases": Path(sys.argv[2]),
    "test_pools": Path(sys.argv[3]),
    "test_key": Path(sys.argv[4]),
    "probe_cases": Path(sys.argv[5]),
    "probe_key": Path(sys.argv[6]),
}
for archive in ("A_first_pass", "B_first_pass", "C_hold_followups"):
    expected_map[archive] = Path("step2/reviewer_packets_test") / (archive + ".zip")
for name, path in expected_map.items():
    if name not in files:
        raise SystemExit(f"ERROR: frozen manifest missing entry {name!r}")
    if not path.exists():
        raise SystemExit(f"ERROR: frozen input file missing: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = files[name]["sha256"]
    if actual != expected:
        raise SystemExit(
            f"ERROR: frozen input SHA-256 mismatch for {name} ({path}): "
            f"expected={expected}, actual={actual}"
        )
print(f"Pre-flight Gate 1 PASSED: verified {len(expected_map)} frozen input SHA-256 checksums.")
PY

echo "=== [Pre-flight Gate 2/2] C-Approval & Oracle Manifest Verification ==="
if [[ "$BLIND_ONLY" == "1" ]]; then
  if [[ -n "$ORACLE_TSV" ]]; then
    echo "ERROR: --oracle-tsv / ORACLE_TSV cannot be used with --blind-only (Oracle requires C approval)." >&2
    exit 1
  fi
  echo "Pre-flight Gate 2: --blind-only enabled; skipping C-approval gate and strictly skipping Oracle stage."
else
  if [[ -z "$APPROVALS_JSON" ]]; then
    echo "ERROR: formal frozen run requires --approvals PATH (or APPROVALS_JSON). Pass --blind-only explicitly to run pre-approval blind stages only." >&2
    exit 1
  fi
fi
PLAN=$("$PY" - "$TEST_KEY" "$APPROVALS_JSON" "$ORACLE_TSV" "$BLIND_ONLY" <<'PY'
import hashlib, json, sys
from pathlib import Path
from src.evaluation import approved_families, frozen_test_ids, human_decisions

key_path = Path(sys.argv[1])
approvals_path = Path(sys.argv[2])
oracle_arg = sys.argv[3]

key_bytes = key_path.read_bytes()
families = json.loads(key_bytes)
blind = sys.argv[4] == "1"
if blind:
    selected = families
else:
    if not approvals_path.is_file():
        raise SystemExit(f"ERROR: approvals manifest not found: {approvals_path}")
    decisions = human_decisions(approvals_path, families, hashlib.sha256(key_bytes).hexdigest())
    selected, _ = approved_families(families, decisions, split="test")
    if not selected:
        raise SystemExit("ERROR: C approvals manifest yielded zero approved test families")

plan = frozen_test_ids(selected, blind_only=blind)
oracle_rows = []
by_inc_case = {f["case_ids"]["incomplete"]: f for f in selected}

if oracle_arg:
    oracle_path = Path(oracle_arg)
    if not oracle_path.exists():
        raise SystemExit(f"ERROR: ORACLE_TSV not found: {oracle_path}")
    rows_checked = 0
    seen_cids = set()
    for lineno, raw in enumerate(oracle_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise SystemExit(f"ERROR: malformed ORACLE_TSV line {lineno} (expected 2 tab-separated columns)")
        cid, opt_id = parts[0].strip(), parts[1].strip()
        if cid in seen_cids:
            raise SystemExit(f"ERROR: duplicate case_id {cid!r} in ORACLE_TSV line {lineno}")
        seen_cids.add(cid)
        fam = by_inc_case.get(cid)
        if fam is None:
            raise SystemExit(f"ERROR: ORACLE_TSV line {lineno} case_id {cid!r} is not a C-approved test incomplete case")
        if "recovery:oracle" not in fam["approved_uses"]:
            raise SystemExit(f"ERROR: ORACLE_TSV line {lineno} family {fam['qid']} lacks C-approved recovery:oracle use")
        if opt_id not in fam["effective_options"]:
            raise SystemExit(
                f"ERROR: ORACLE_TSV line {lineno} option {opt_id!r} is not in C-approved effective_options "
                f"{fam['effective_options']} for {fam['qid']}"
            )
        oracle_rows.append(cid + "\t" + opt_id)
        rows_checked += 1
    if rows_checked == 0:
        raise SystemExit("ERROR: ORACLE_TSV contained zero active entries")
print(json.dumps({**plan, "approved_oracle.tsv": oracle_rows}))
PY
)
echo "Pre-flight Gate 2 PASSED."
"$PY" - "$TEST_KEY" "$TEST_CASES" "$TEST_POOLS" <<'PY'
import json, sys
from pathlib import Path
from step2.build_test_and_probes import verify_cross_item_leakage
from src.evaluation import read_jsonl

key, cases, pools = map(Path, sys.argv[1:])
try:
    verify_cross_item_leakage(json.loads(key.read_text()), read_jsonl(cases), read_jsonl(pools))
except ValueError as error:
    raise SystemExit(f"Frozen Test is on hold: {error}")
PY
if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "=== --preflight-only completed cleanly with 0 API calls ==="
  exit 0
fi

ARM_MAIN="$OUT_DIR/arms/main_with_gap"
ARM_NO_GAP="$OUT_DIR/arms/selector_without_gap"
ARM_ORACLE="$OUT_DIR/arms/oracle_recovery"
ARM_PROBES_REVOKE="$OUT_DIR/arms/probes_revoke_only"
ARM_PROBES_EDIT="$OUT_DIR/arms/probes_allow_edit"

mkdir -p "$ARM_MAIN" "$ARM_NO_GAP" "$ARM_PROBES_REVOKE" "$ARM_PROBES_EDIT"

seed_cache_only() {
  local src_dir="$1"
  local dst_dir="$2"
  mkdir -p "$dst_dir"
  if [[ ! -f "$src_dir/cache.db" ]]; then
    return 0
  fi
  "$PY" - "$src_dir/cache.db" "$dst_dir/cache.db" <<'PY'
import sqlite3, sys
from contextlib import closing
from pathlib import Path

src_db = Path(sys.argv[1])
dst_db = Path(sys.argv[2])

with closing(sqlite3.connect(dst_db, timeout=30)) as dst, dst:
    dst.execute("PRAGMA journal_mode=WAL")
    dst.execute(
        "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, reply TEXT NOT NULL)"
    )
    dst.execute(
        "CREATE TABLE IF NOT EXISTS stage (name TEXT, key TEXT, payload TEXT NOT NULL, PRIMARY KEY(name,key))"
    )
    with closing(sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=30)) as src:
        for key, reply in src.execute("SELECT key, reply FROM cache"):
            dst.execute("INSERT OR IGNORE INTO cache VALUES (?,?)", (key, reply))
            (saved,) = dst.execute("SELECT reply FROM cache WHERE key=?", (key,)).fetchone()
            if saved != reply:
                raise SystemExit(f"ERROR: cache.db collision for key {key} during WAL-safe sync")
        for name, key, payload in src.execute("SELECT name, key, payload FROM stage"):
            dst.execute("INSERT OR IGNORE INTO stage VALUES (?,?,?)", (name, key, payload))
            (saved,) = dst.execute(
                "SELECT payload FROM stage WHERE name=? AND key=?", (name, key)
            ).fetchone()
            if saved != payload:
                raise SystemExit(
                    f"ERROR: stage collision for ({name}, {key}) during WAL-safe sync"
                )
PY
}

# Extract deterministic case-id manifests from frozen keys
"$PY" - "$PLAN" "$PROBE_KEY" "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path

plan = json.loads(sys.argv[1])
probe_keys = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
out = Path(sys.argv[3])
probe_ci = [
    cid
    for k in probe_keys
    for cid in (k["case_ids"]["complete"], k["case_ids"]["incomplete"])
]

plan["probe_case_ids.txt"] = probe_ci
for filename, ids in plan.items():
    (out / filename).write_text("".join(value + "\n" for value in ids), encoding="utf-8")
PY

if [[ -s "$OUT_DIR/test_all_case_ids.txt" ]]; then
  echo "=== [Stage 1/4] Main Test 5-Arm Diagnosis -> $ARM_MAIN ==="
  "$PY" -m "$BATCH_MODULE" \
    --cases "$TEST_CASES" \
    --case-ids-file "$OUT_DIR/test_all_case_ids.txt" \
    --methods direct,structured,identify_verify,certify_fixed,combined \
    --revoke-only \
    --model "$MODEL" --release "$RELEASE" \
    --out "$ARM_MAIN" \
    --budget-db "$OUT_DIR/budget.sqlite3" --max-usd "$MAX_USD" \
    --max-concurrency 1 --skip-completed \
    --max-consecutive-errors 4 --max-error-rate 0.25 --min-attempts-for-rate 15
fi

if [[ -s "$OUT_DIR/test_incomplete_ids.txt" ]]; then
  echo "=== [Stage 2/4] Paired Selector (with_gap=True) -> $ARM_MAIN (reuses sealed cache) ==="
  "$PY" -m "$BATCH_MODULE" \
    --cases "$TEST_CASES" \
    --case-ids-file "$OUT_DIR/test_incomplete_ids.txt" --repair-ids-file "$OUT_DIR/test_selector_repair_ids.txt" \
    --methods direct,structured,identify_verify,certify_fixed,combined \
    --revoke-only --pool "$TEST_POOLS" \
    --model "$MODEL" --release "$RELEASE" \
    --out "$ARM_MAIN" \
    --budget-db "$OUT_DIR/budget.sqlite3" --max-usd "$MAX_USD" \
    --max-concurrency 1 --skip-completed \
    --max-consecutive-errors 4 --max-error-rate 0.25 --min-attempts-for-rate 10

  echo "=== [Stage 3/4] Paired Selector Ablation (without-gap) -> $ARM_NO_GAP (isolated attempts/) ==="
  seed_cache_only "$ARM_MAIN" "$ARM_NO_GAP"
  "$PY" -m "$BATCH_MODULE" \
    --cases "$TEST_CASES" \
    --case-ids-file "$OUT_DIR/test_incomplete_ids.txt" --repair-ids-file "$OUT_DIR/test_selector_repair_ids.txt" \
    --methods combined \
    --revoke-only --pool "$TEST_POOLS" --without-gap \
    --model "$MODEL" --release "$RELEASE" \
    --out "$ARM_NO_GAP" \
    --budget-db "$OUT_DIR/budget.sqlite3" --max-usd "$MAX_USD" \
    --max-concurrency 1 --skip-completed \
    --max-consecutive-errors 4 --max-error-rate 0.25 --min-attempts-for-rate 8
fi

if [[ -s "$OUT_DIR/approved_oracle.tsv" ]]; then
  echo "=== [Stage 3b/4] C-Approved Oracle Recovery (--oracle-option-id) -> $ARM_ORACLE ==="
  seed_cache_only "$ARM_MAIN" "$ARM_ORACLE"
  while IFS=$'\t' read -r cid opt_id || [[ -n "${cid:-}" ]]; do
    cid="${cid%$'\r'}"
    opt_id="${opt_id%$'\r'}"
    [[ -z "$cid" || "$cid" == \#* ]] && continue
    for method in direct structured identify_verify certify_fixed combined; do
      if "$PY" - "$ARM_ORACLE" "$cid" "$method" "$opt_id" "$MODEL" "$RELEASE" <<'PY'
import json, os, sys
from argparse import Namespace
from pathlib import Path
from src.batch import build_profile

arm_dir, cid, method, opt_id, model, release = sys.argv[1:7]
profile = build_profile(
    Namespace(
        model=model,
        base_url="https://api.deepseek.com",
        release=release,
        key_env="DEEPSEEK_API_KEY",
        deepseek_settings=True,
        max_tokens=6000,
        mode="stream",
        revoke_only=True,
        no_reread=False,
    )
)
attempts_dir = Path(arm_dir) / "attempts"
if attempts_dir.is_dir():
    for path in sorted(attempts_dir.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if (
            rec.get("case_id") == cid
            and rec.get("method") == method
            and rec.get("profile") == profile
            and rec.get("repair_mode") == "oracle"
            and rec.get("oracle_option_id") == opt_id
        ):
            if rec.get("attempt_status") == "VALID":
                raise SystemExit(0)
            if os.environ.get("TRACK2_RESUME_RECORDED") == "1":
                from scripts.resume_track2 import is_model_error
                if is_model_error(rec):
                    raise SystemExit(0)
raise SystemExit(1)
PY
      then
        continue
      fi
      oracle_command=("$PY" -m src.cli)
      if [[ "$BATCH_MODULE" == scripts.resume_track2 ]]; then
        oracle_command=("$PY" -m scripts.resume_track2 oracle)
      fi
      "${oracle_command[@]}" \
        --cases "$TEST_CASES" --case-id "$cid" \
        --method "$method" --revoke-only \
        --pool "$TEST_POOLS" --oracle-option-id "$opt_id" \
        --model "$MODEL" --release "$RELEASE" \
        --out "$ARM_ORACLE" \
        --budget-db "$OUT_DIR/budget.sqlite3" --max-usd "$MAX_USD" \
        --max-concurrency 1
    done
  done < "$OUT_DIR/approved_oracle.tsv"
fi

echo "=== [Stage 4a/4] Full-Doc Rule Probes (certify_fixed + revoke-only) -> $ARM_PROBES_REVOKE ==="
"$PY" -m "$BATCH_MODULE" \
  --cases "$PROBE_CASES" \
  --case-ids-file "$OUT_DIR/probe_case_ids.txt" \
  --methods certify_fixed,combined \
  --revoke-only \
  --model "$MODEL" --release "$RELEASE" \
  --out "$ARM_PROBES_REVOKE" \
  --budget-db "$OUT_DIR/probes_budget.sqlite3" --max-usd "$PROBES_MAX_USD" \
  --max-concurrency 1 --skip-completed \
  --max-consecutive-errors 4 --max-error-rate 0.30 --min-attempts-for-rate 8

echo "=== [Stage 4b/4] Full-Doc Rule Probes (allow-edit) -> $ARM_PROBES_EDIT (isolated attempts/) ==="
seed_cache_only "$ARM_PROBES_REVOKE" "$ARM_PROBES_EDIT"
"$PY" -m "$BATCH_MODULE" \
  --cases "$PROBE_CASES" \
  --case-ids-file "$OUT_DIR/probe_case_ids.txt" \
  --methods combined \
  --model "$MODEL" --release "$RELEASE" \
  --out "$ARM_PROBES_EDIT" \
  --budget-db "$OUT_DIR/probes_budget.sqlite3" --max-usd "$PROBES_MAX_USD" \
  --max-concurrency 1 --skip-completed \
  --max-consecutive-errors 4 --max-error-rate 0.30 --min-attempts-for-rate 8

echo "=== Frozen Test + Full-Doc Probes batch completed cleanly (all arms isolated) ==="
