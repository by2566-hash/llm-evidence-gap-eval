"""One approved, unscored Dev run. Run from the project with python -m src.flash_pilot."""

import asyncio
import os
import sqlite3
from argparse import Namespace
from contextlib import closing
from pathlib import Path

from . import cli
from .model import Config, HTTPTransport

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "runs" / "flash_demo"
CASE_ID = "demo-acorn"
# Nanodollars per token, using peak, uncached Flash rates (2026-12-01).
INPUT_RATE, OUTPUT_RATE = 300, 1200
CONTEXT_LIMIT = 1_048_576
CAP = 1_000_000_000


class PilotTransport:
    def __init__(self, db, transport):
        self.db = db
        self.transport = transport
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS reservations (amount INTEGER NOT NULL)"
            )
            used, = conn.execute("SELECT COALESCE(SUM(amount), 0) FROM reservations").fetchone()
        ceiling = CONTEXT_LIMIT * INPUT_RATE + Config().max_tokens * OUTPUT_RATE
        # When only one full reservation fits, a Walker waits for the Reader's usage.
        self.slots = asyncio.Semaphore(2 if CAP - used >= 2 * ceiling else 1)

    def reserve(self, amount):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            (used,) = conn.execute(
                "SELECT COALESCE(SUM(amount), 0) FROM reservations"
            ).fetchone()
            if used + amount > CAP:
                raise RuntimeError("Flash pilot budget cannot cover another request")
            return conn.execute(
                "INSERT INTO reservations VALUES (?)", (amount,)
            ).lastrowid

    async def stream(self, config, body):
        if (
            config != Config()
            or body["model"] != "deepseek-flash"
            or body["max_tokens"] != config.max_tokens
        ):
            raise ValueError("pilot pricing requires the approved Flash configuration")
        async with self.slots:
            # Reserve a full context, even on a short prompt. A crash, cancellation
            # or missing usage leaves the reservation in the same on-disk ledger.
            ceiling = CONTEXT_LIMIT * INPUT_RATE + config.max_tokens * OUTPUT_RATE
            row = self.reserve(ceiling)
            usage = None
            async for packet in self.transport.stream(config, body):
                usage = packet.get("usage") or usage
                yield packet
            if isinstance(usage, dict):
                inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if (
                    type(inp) is int
                    and 0 < inp <= CONTEXT_LIMIT
                    and type(out) is int
                    and 0 < out <= config.max_tokens
                    and usage.get("total_tokens") == inp + out
                ):
                    settled = inp * INPUT_RATE + out * OUTPUT_RATE
                    with closing(sqlite3.connect(self.db)) as conn, conn:
                        conn.execute(
                            "UPDATE reservations SET amount=? WHERE rowid=?",
                            (settled, row),
                        )


async def run():
    cfg = Config()
    if not os.environ.get(cfg.key_env):
        raise SystemExit(
            f"Set {cfg.key_env} in the run environment to start the example."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    args = Namespace(
        model=cfg.model,
        base_url=cfg.base_url,
        release=cfg.release_tag,
        key_env=cfg.key_env,
        deepseek_settings=True,
        max_tokens=cfg.max_tokens,
        out=OUT,
        mode="stream",
        cases=PROJECT / "examples/cases.jsonl",
        case_id=CASE_ID,
        method="all",
        from_stage2=None,
        no_reread=False,
        revoke_only=False,
        pool=None,
        without_gap=False,
    )
    return await cli.main(
        args, transport=PilotTransport(OUT / "budget.sqlite3", HTTPTransport())
    )


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
