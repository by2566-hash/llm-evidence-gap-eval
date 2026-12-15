"""Offline course replay. Launch from any directory using Python 3.11+."""
import json
from pathlib import Path
import subprocess
import sys

REPLAY = Path(__file__).resolve().parents[1] / "replay"


def run(script, expected=None):
    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-B", script],
        cwd=REPLAY, check=True, stdout=subprocess.PIPE,
    )
    value = json.loads(proc.stdout)
    if expected and value != json.loads((REPLAY / expected).read_text()):
        raise SystemExit(f"{script}: output differs from {expected}")
    print(f"PASS {script}")
    return value


def main():
    if not __debug__ or sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or newer without -O")
    run("reproduce.py", "expected.json")
    pairs = run("paired_checks.py", "paired_expected.json")
    extra = run("supplement_checks.py")
    for key in ("original_gap", "selection", "recovery"):
        row = pairs[key]
        print(f"{key}: gains={len(row['gains'])}, losses={len(row['losses'])}, exact p={row['p']:.5f}")
    for name, values in extra["diagnoses"].items():
        print(f"{name}: post hoc diagnosis {values['total']}/{values['denominator']}")


if __name__ == "__main__":
    main()
