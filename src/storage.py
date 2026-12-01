import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .contracts import Diagnosis, canonical, digest

STAGES = (
    "stage1_planner",
    "stage2_reader",
    "stage3_walker",
    "stage4_sealed",
    "stage5_repair",
)


class Ledger:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "cache.db"
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, reply TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS stage (name TEXT, key TEXT, payload TEXT NOT NULL, PRIMARY KEY(name,key))"
            )

    def connect(self):
        return sqlite3.connect(self.db, timeout=30)

    def cached(self, key):
        with closing(self.connect()) as db:
            row = db.execute("SELECT reply FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put_cache(self, key, reply):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO cache VALUES (?,?)", (key, canonical(reply))
            )
            (saved,) = db.execute(
                "SELECT reply FROM cache WHERE key=?", (key,)
            ).fetchone()
            if saved != canonical(reply):
                raise ValueError(
                    "concurrent cache writer produced a different response"
                )

    def write(self, stage, key, data):
        if stage not in STAGES:
            raise ValueError("unknown stage")
        record = {"key": key, "data": data, "sha256": digest([stage, key, data])}
        body = canonical(record)
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO stage VALUES (?,?,?)", (stage, key, body))
            (previous,) = db.execute(
                "SELECT payload FROM stage WHERE name=? AND key=?", (stage, key)
            ).fetchone()
            if body != previous:
                raise ValueError("immutable stage collision")
        return record

    def read(self, stage, key):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM stage WHERE name=? AND key=?", (stage, key)
            ).fetchone()
        if not row:
            raise ValueError("missing recorded stage")
        record = json.loads(row[0])
        if (
            record["key"] != key
            or digest([stage, key, record["data"]]) != record["sha256"]
        ):
            raise ValueError("invalid stage digest")
        return record

    def seal(self, run_id, case, method, diagnosis):
        diagnosis.check(case)
        return self.write(
            "stage4_sealed",
            run_id,
            dict(
                case_sha256=digest(case),
                method=method,
                diagnosis=diagnosis.model_dump(mode="json"),
            ),
        )

    def open_seal(self, run_id, case):
        record = self.read("stage4_sealed", run_id)
        if record["data"]["case_sha256"] != digest(case):
            raise ValueError("seal belongs to a different input")
        return Diagnosis.model_validate(record["data"]["diagnosis"]).check(case)

    def export(self):
        # SQLite is authoritative. Rebuild a complete per-stage view after interrupted exports.
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for stage in STAGES:
                rows = db.execute(
                    "SELECT payload FROM stage WHERE name=? ORDER BY key", (stage,)
                )
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=self.root, delete=False, encoding="utf-8"
                ) as f:
                    for (row,) in rows:
                        f.write(row + "\n")
                os.replace(f.name, self.root / (stage + ".jsonl"))
