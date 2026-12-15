"""Run synthetic regression suites in separate interpreters, with outbound calls denied."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    "compact_combined_dev",
    "compact_logic_dev",
    "structured_repair_dev",
    "structured_mechanisms_dev",
)


def guard(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "os.system", "subprocess.Popen"}:
        raise RuntimeError(f"Unexpected I/O in offline test: {event}")


# Only these tests require the original private production receipts.
OWNER_ONLY = {
    "test_logic.ProofChecks.test_07_prior_gate",
    "test_scope_check.SourceScope.test_live_archive_read_only",
}


def portable(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from portable(test)
        elif test.id() in OWNER_ONLY or test.id().startswith("test_resume.RecoveryTests."):
            print("Owner archive required:", test.id(), flush=True)
        else:
            yield test


def main():
    if not __debug__ or sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11+ with assertions enabled")
    if len(sys.argv) == 1:
        env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG", "SYSTEMROOT") if k in os.environ}
        failed = []
        for name in SUITES:
            print(f"Testing {name}", flush=True)
            p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), name],
                               cwd=ROOT, env=env)
            if p.returncode:
                failed.append(name)
        if failed:
            raise SystemExit(f"Failed: {failed}")
        return
    if len(sys.argv) != 2 or sys.argv[1] not in SUITES:
        raise SystemExit("Unknown test group")
    sys.addaudithook(guard)
    folder = ROOT / "experiments" / sys.argv[1]
    sys.path[:0] = [str(folder), str(ROOT)]
    if folder.name == "structured_mechanisms_dev":
        import asyncio
        import mechanisms as m

        for study in ("e11", "e12"):
            items, jobs, _, meta = asyncio.run(m.plan(study))
            if m.digest(meta) != (folder / f"{study}.sha256").read_text().strip():
                raise RuntimeError(f"Protocol hash mismatch: {study}")
            print(f"PASS {study}: {len(items)} inputs, {len(jobs)//2} pairs, {m.digest(meta)}", flush=True)
    suite = unittest.defaultTestLoader.discover(str(folder))
    suite = unittest.TestSuite(portable(suite))
    if not suite.countTestCases() or not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
