"""Offline suite for the team checkout. Never import owner-only packet builders."""
from pathlib import Path
import sys
import unittest
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
# These six modules import restricted builders or read private review fixtures.
RESTRICTED = {
    "test_batch_and_packets", "test_phase3a_tooling", "test_preview",
    "test_priority3_dryrun", "test_reviewer_packets", "test_test_and_probes",
}


def main():
    if not __debug__:
        raise SystemExit("Run without -O.")
    sys.path[:0] = [str(ROOT), str(TESTS)]
    names = sorted(p.stem for p in TESTS.glob("test_*.py") if p.stem not in RESTRICTED)
    # The remaining class in this module reads owner adjudication materials.
    names[names.index("test_evaluation")] = "test_evaluation.Metrics"
    print("Owner-only exclusions:", *sorted(RESTRICTED), "test_evaluation.ReviewImport", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    if not suite.countTestCases() or not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    subprocess.run([sys.executable, "-B", str(ROOT / "replay/reproduce.py")],
                   cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
    print("Frozen counts, family bootstrap and development replay match expected.json")


if __name__ == "__main__":
    main()
