import io
import json
import os
import sqlite3
import tempfile
import unittest
from argparse import Namespace
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src import cli
from src.flash_pilot import PilotTransport
from src.model import Config, load_dotenv
from test_step2 import CASE, FixtureTransport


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

    async def test_cli_budget_db_enforces_max_usd_cap_and_records_allow_edit(self):
        class UsageWire(FixtureTransport):
            async def stream(self, config, body):
                async for pkt in super().stream(config, body):
                    if "usage" in pkt:
                        pkt = {
                            **pkt,
                            "usage": {
                                **pkt["usage"],
                                "total_tokens": pkt["usage"]["prompt_tokens"]
                                + pkt["usage"]["completion_tokens"],
                            },
                        }
                    yield pkt

        wire = UsageWire()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases_path = root / "cases.jsonl"
            cases_path.write_text(CASE.model_dump_json() + "\n", encoding="utf-8")
            budget_db = root / "budget.sqlite3"
            args = Namespace(
                out=root / "run1",
                cases=cases_path,
                case_id=CASE.case_id,
                method="direct",
                pool=None,
                without_gap=False,
                model="deepseek-flash",
                release="DeepSeek-V4.1-Flash-1017",
                key_env="NLP_TEST_FIXTURE_KEY",
                base_url="https://example.invalid",
                deepseek_settings=True,
                max_tokens=6000,
                mode="stream",
                revoke_only=True,
                no_reread=False,
                from_stage2=None,
                oracle_option_id=None,
                budget_db=budget_db,
                max_usd=0.50,
            )
            buf = io.StringIO()
            with (
                patch("src.model.HTTPTransport", return_value=wire),
                redirect_stdout(buf),
            ):
                rc = await cli.main(args)
            self.assertEqual(rc, 0)
            rec = json.loads(buf.getvalue())
            self.assertIs(rec["allow_edit"], False)
            with closing(sqlite3.connect(budget_db)) as conn:
                rows = conn.execute("SELECT amount FROM reservations").fetchall()
            self.assertEqual(len(rows), 1)
            # Fixture usage: 7*300 + 5*1200 = 8100 nanodollars
            self.assertEqual(rows[0][0], 8100)

            # Now a cap below the Flash ceiling (321,772,800) must block before any transport call
            before_calls = len(wire.bodies)
            args.out = root / "run2"
            args.max_usd = 0.01
            buf2 = io.StringIO()
            with (
                patch("src.model.HTTPTransport", return_value=wire),
                redirect_stdout(buf2),
            ):
                rc2 = await cli.main(args)
            self.assertEqual(rc2, 1)
            rec2 = json.loads(buf2.getvalue())
            self.assertEqual(rec2["attempt_status"], "ERROR")
            self.assertIn("budget", rec2["error"].lower())
            self.assertEqual(len(wire.bodies), before_calls)

    def test_load_dotenv_and_gitignore(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# comment\n"
                "NEW_TEST_VAR=secret_value\n"
                "export QUOTED_TEST_VAR='quoted_value'\n"
                "EXISTING_TEST_VAR=from_file\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ, {"EXISTING_TEST_VAR": "from_env"}, clear=False
            ):
                os.environ.pop("NEW_TEST_VAR", None)
                os.environ.pop("QUOTED_TEST_VAR", None)
                loaded = load_dotenv(env_file)
                self.assertEqual(os.environ.get("NEW_TEST_VAR"), "secret_value")
                self.assertEqual(os.environ.get("QUOTED_TEST_VAR"), "quoted_value")
                self.assertEqual(os.environ.get("EXISTING_TEST_VAR"), "from_env")
                self.assertTrue(all(v is True for v in loaded.values()))
        gitignore = Path(__file__).resolve().parents[1] / ".gitignore"
        self.assertTrue(gitignore.is_file())
        lines = gitignore.read_text(encoding="utf-8").splitlines()
        self.assertIn(".env", lines)
        self.assertIn(".env*", lines)
