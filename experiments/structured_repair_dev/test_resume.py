"""Run against copies of the incident snapshot only, with a local fake provider."""

import asyncio
import fcntl
from http.client import IncompleteRead
import json
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import resume_dev as recovery
from test_dev import Fixture


class Faults:
    def __init__(self, faults):
        self.faults = list(faults)
        self.requests = []
        self.fake = Fixture()

    async def stream(self, cfg, body):
        self.requests.append((cfg.model, recovery.dev.digest(body)))
        if self.faults:
            error = self.faults.pop(0)
            if error == "invalid_json":
                yield dict(model=cfg.model, choices=[dict(delta=dict(content="{"), finish_reason="stop")],
                           usage=dict(prompt_tokens=80, completion_tokens=60, total_tokens=140))
                return
            if error:
                yield dict(model=cfg.model, choices=[dict(delta=dict(content="discard me"))])
                raise error
        async for packet in self.fake.stream(cfg, body):
            yield packet


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "replica"
        archive = recovery.ROOT / recovery.RECOVERY / "pre_recovery.zip"
        if archive.exists():
            with ZipFile(archive) as z:
                z.extractall(self.out)
        else:
            shutil.copytree(recovery.ROOT, self.out)
        self.delays = []

    async def sleep(self, seconds):
        self.delays.append(seconds)

    def run_copy(self, provider):
        return asyncio.run(recovery.resume(self.out, provider, self.sleep))

    def test_original_guard_and_ledger(self):
        state = self.run_copy(None)
        self.assertEqual((state["receipts"], state["exposure_usd"]), (86, 0.13971624))
        provider = Faults([])
        with self.assertRaisesRegex(RuntimeError, "Reconcile"):
            asyncio.run(recovery.dev.execute(self.out, recovery.KEY, ["e10", "e13"],
                                            recovery.dev.Decimal("2"), provider))
        self.assertEqual(provider.requests, [])

    def test_repeated_reset_limit_survives_restart(self):
        provider = Faults([ConnectionResetError(54, "reset"), ValueError("SSE disconnected before DONE")])
        with self.assertRaisesRegex(RuntimeError, "Network attempt stopped"):
            self.run_copy(provider)
        self.assertEqual(self.delays, [2, 4])
        self.assertEqual(len(provider.requests), 2)
        self.assertEqual(provider.requests[0], provider.requests[1])
        state = self.run_copy(None)
        self.assertEqual(state["reserved_unknown_usd"], 3 * 17_030_400 / 1e9)
        self.assertEqual(state["receipts"], 86)
        self.assertEqual((self.out / recovery.FIRST).read_text(), recovery.REQUEST)
        with self.assertRaisesRegex(RuntimeError, "Retry limit"):
            self.run_copy(provider)
        self.assertEqual(len(provider.requests), 2)

    def test_shared_budget_stops_before_another_dispatch(self):
        provider = Faults([TimeoutError()])
        with patch.object(recovery, "CAP", 139_716_240 + 17_030_400):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                self.run_copy(provider)
            self.assertEqual(self.run_copy(None)["remaining_usd"], 0)
            with self.assertRaisesRegex(RuntimeError, "budget"):
                self.run_copy(provider)
        self.assertEqual(len(provider.requests), 1)

    def test_unchanged_baseline_and_lock_required(self):
        provider = Faults([])
        with (self.out / "lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.run_copy(provider)
        unknown = self.out / "e10/extra.pending"
        unknown.write_text("unexpected")
        with self.assertRaisesRegex(RuntimeError, "initial state"):
            self.run_copy(provider)
        unknown.unlink()
        next(self.out.rglob("calls/*.json")).unlink()
        with self.assertRaisesRegex(RuntimeError, "Original receipts"):
            self.run_copy(provider)
        self.assertFalse(provider.requests)

    def test_stop_on_nontransient_error(self):
        provider = Faults([RuntimeError("provider configuration error")])
        with self.assertRaisesRegex(RuntimeError, "Network attempt stopped"):
            self.run_copy(provider)
        self.assertEqual(len(provider.requests), 1)
        self.assertFalse(self.run_copy(None)["pending"]["retryable"])

    def test_restart_in_e13_preserves_e10_and_v_reuse(self):
        # Interrupt the backoff just after the first failed E13 attempt.
        provider = Faults([None] * 202 + [ConnectionResetError(54, "reset")])
        provider.fake = Fixture(missing=False)

        async def interrupt(delay):
            if len(provider.requests) == 203:
                raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(recovery.resume(self.out, provider, interrupt))
        self.assertEqual(len(provider.requests), 203)
        state = self.run_copy(None)
        self.assertEqual(state["by_study"], {"e10": 288})
        self.assertTrue(state["pending"]["marker"].startswith("e13/"))
        summary = (self.out / "e10/summary.json").read_bytes()
        state = self.run_copy(provider)
        self.assertEqual(state["by_study"], {"e10": 288, "e13": 252})
        self.assertEqual((self.out / "e10/summary.json").read_bytes(), summary)
        self.assertEqual(len(provider.requests), 203 + 252)
        self.assertEqual(provider.requests[202], provider.requests[203])
        self.assertEqual(self.delays, [2])
        rows = [json.loads(line) for line in (self.out / "e13/records.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 324)
        self.assertEqual(sum(row["reused"] for row in rows), 72)
        self.assertEqual(state["infrastructure_interruptions"], 2)

    def test_unknown_reservation_blocks_before_dispatch(self):
        provider = Faults([])
        with closing(sqlite3.connect(self.out / "budget.sqlite3")) as db, db:
            db.execute("INSERT INTO reservations VALUES (?)", (17_030_400,))
        with self.assertRaisesRegex(RuntimeError, "initial state"):
            self.run_copy(provider)
        self.assertEqual(provider.requests, [])

    def test_full_schedule_retry_and_replay(self):
        # No JSON resampling. The malformed complete reply is a model error.
        saved = {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("calls/*.json")}
        original = recovery.reservations(self.out)
        original_budget = (self.out / "budget.sqlite3").read_bytes()
        provider = Faults([IncompleteRead(b"partial"), None, "invalid_json",
                           ConnectionResetError(54, "reset"), ValueError("SSE disconnected before DONE")])
        state = self.run_copy(provider)
        self.assertEqual(self.delays, [2, 4, 2, 4])
        self.assertEqual(len(provider.requests), 612 - 86 + 3)
        self.assertEqual(len(set(provider.requests[3:6])), 1)
        self.assertEqual(state["by_study"], {"e10": 288, "e13": 324})
        self.assertEqual(state["infrastructure_interruptions"], 4)
        self.assertLessEqual(state["exposure_usd"], 2)
        self.assertEqual(recovery.reservations(self.out)[:87], original)
        for name, data in saved.items():
            self.assertEqual((self.out / name).read_bytes(), data)
        with ZipFile(self.out / recovery.RECOVERY / "pre_recovery.zip") as z:
            self.assertEqual(z.read(str(recovery.FIRST)).decode(), recovery.REQUEST)
            self.assertEqual(z.read("budget.sqlite3"), original_budget)
        rows = [json.loads(line) for line in (self.out / "e10/records.jsonl").read_text().splitlines()]
        self.assertEqual(rows[86]["request"], recovery.REQUEST)
        self.assertIsNotNone(rows[86]["diagnosis"])
        self.assertEqual(rows[87]["action"], "ERROR")
        self.assertEqual(sum(r["action"] == "ERROR" for r in rows[86:]), 1)
        self.assertEqual(self.run_copy(provider), state)
        self.assertEqual(len(provider.requests), 529)

if __name__ == "__main__":
    unittest.main()
