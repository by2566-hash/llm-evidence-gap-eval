import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.flash_pilot import PilotTransport
from src.model import Config


class Wire:
    def __init__(self, usage=None, fail=False):
        self.usage, self.fail = usage, fail
        self.calls = 0

    async def stream(self, config, body):
        self.calls += 1
        if self.fail:
            raise TimeoutError
        yield {"usage": self.usage}


class PilotBudget(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "budget.sqlite3"

    async def request(self, wire):
        cfg = Config()
        pilot = PilotTransport(self.db, wire)
        return [
            p
            async for p in pilot.stream(
                cfg, {"model": cfg.model, "max_tokens": cfg.max_tokens}
            )
        ]

    async def test_failed_requests_and_missing_usage_survive_restart(self):
        timeout = Wire(fail=True)
        with self.assertRaises(TimeoutError):
            await self.request(timeout)
        await self.request(Wire())
        await self.request(
            Wire({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        )
        blocked = Wire()
        with self.assertRaisesRegex(RuntimeError, "budget"):
            await self.request(blocked)
        self.assertEqual(blocked.calls, 0)

    async def test_clean_usage_releases_unused_reservation(self):
        for _ in range(5):
            await self.request(
                Wire(
                    {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
                )
            )
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(
                conn.execute("select sum(amount) from reservations").fetchone(),
                (210000,),
            )
