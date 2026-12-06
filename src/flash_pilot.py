"""One approved, unscored Dev run. Run from the project with python -m src.flash_pilot."""

import asyncio
import os
import sqlite3
from argparse import Namespace
from contextlib import closing
from pathlib import Path

from .model import Config, HTTPTransport, load_dotenv

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "runs" / "flash_pilot_01"
CASE_ID = "5d04f8875bd9fa1477"
# Nanodollars per token, using peak, uncached rates (2026-12-01).
INPUT_RATE, OUTPUT_RATE = 300, 1200
CONTEXT_LIMIT = 1_048_576
CAP = 1_000_000_000
MODEL_PRICING = {
    "deepseek-flash": (300, 1200, 1_048_576),
    "deepseek-v4-pro": (1320, 3960, 1_048_576),
    "deepseek-chat": (300, 1200, 131_072),
    "gpt-4o-2024-11-20": (2500, 10000, 128_000),
}


class BudgetTransport:
    def __init__(
        self,
        db,
        transport,
        *,
        cap_nanodollars=CAP,
        expected_config=None,
        pricing=MODEL_PRICING,
        max_concurrency=None,
    ):
        self.db = Path(db)
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.transport = transport
        self.cap_nanodollars = int(cap_nanodollars)
        self.expected_config = expected_config
        self.pricing = dict(pricing)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS reservations (amount INTEGER NOT NULL)"
            )
            (used,) = conn.execute(
                "SELECT COALESCE(SUM(amount), 0) FROM reservations"
            ).fetchone()
        ceiling = self.ceiling_for(expected_config or Config())
        # When only one full reservation fits, a Walker waits for the Reader's usage.
        auto_slots = 2 if self.cap_nanodollars - used >= 2 * ceiling else 1
        if max_concurrency is not None:
            if int(max_concurrency) < 1:
                raise ValueError("max_concurrency must be >= 1")
            auto_slots = min(auto_slots, int(max_concurrency))
        self.slots = asyncio.Semaphore(auto_slots)

    def rates_for(self, model_name):
        if model_name not in self.pricing:
            raise ValueError(f"unsupported model for budget pricing: {model_name}")
        return self.pricing[model_name]

    def ceiling_for(self, config):
        input_rate, output_rate, context_limit = self.rates_for(config.model)
        return context_limit * input_rate + config.max_tokens * output_rate

    def reserve(self, amount):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            (used,) = conn.execute(
                "SELECT COALESCE(SUM(amount), 0) FROM reservations"
            ).fetchone()
            if used + amount > self.cap_nanodollars:
                raise RuntimeError("Run budget cannot cover another request")
            return conn.execute(
                "INSERT INTO reservations VALUES (?)", (amount,)
            ).lastrowid

    async def stream(self, config, body):
        if self.expected_config is not None and config != self.expected_config:
            raise ValueError("budget pricing requires the approved model configuration")
        if (
            body.get("model") != config.model
            or body.get("max_tokens") != config.max_tokens
        ):
            raise ValueError("budget pricing requires matching model and max_tokens")
        input_rate, output_rate, context_limit = self.rates_for(config.model)
        ceiling = context_limit * input_rate + config.max_tokens * output_rate
        async with self.slots:
            # Reserve a full context, even on a short prompt. A crash, cancellation
            # or missing usage leaves the reservation in the same on-disk ledger.
            row = self.reserve(ceiling)
            usage = None
            async for packet in self.transport.stream(config, body):
                usage = packet.get("usage") or usage
                yield packet
            if isinstance(usage, dict):
                inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if (
                    type(inp) is int
                    and 0 < inp <= context_limit
                    and type(out) is int
                    and 0 < out <= config.max_tokens
                    and usage.get("total_tokens") == inp + out
                ):
                    settled = inp * input_rate + out * output_rate
                    with closing(sqlite3.connect(self.db)) as conn, conn:
                        conn.execute(
                            "UPDATE reservations SET amount=? WHERE rowid=?",
                            (settled, row),
                        )


class PilotTransport(BudgetTransport):
    def __init__(self, db, transport):
        super().__init__(
            db,
            transport,
            cap_nanodollars=CAP,
            expected_config=Config(),
            pricing={"deepseek-flash": (INPUT_RATE, OUTPUT_RATE, CONTEXT_LIMIT)},
        )


async def run():
    from . import cli

    load_dotenv()
    cfg = Config()
    if not os.environ.get(cfg.key_env):
        raise SystemExit(
            f"Set {cfg.key_env} in the run environment to start the approved pilot."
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
        cases=PROJECT / "step2/preview/blind/cases.jsonl",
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
