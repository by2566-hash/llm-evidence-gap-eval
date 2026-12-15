"""Offline only. V0 calls Runner.run unchanged. VS changes exactly one statement in a private copy."""

# ruff: noqa: E402
import hashlib
import json
import sys
import sqlite3
import inspect
import textwrap
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from src import pipeline
from src.storage import Ledger
from src.contracts import BlindCase, digest
from src.pipeline import Runner

GATE = "open required checklist item"


def no_network(evt, args):
    if evt.startswith("socket.") or evt in ("subprocess.Popen", "os.system"):
        raise RuntimeError("offline only")


if not __debug__:
    raise RuntimeError("Assertions required")


def isolated():
    # Only the hash-pinned local function is compiled. Responses are parsed as JSON.
    src = Path(pipeline.__file__).read_bytes()
    if (
        hashlib.sha256(src).hexdigest()
        != "74bc7d8e19c1579fb4e039a36c0be598238eb0b3b4fb78c480aecaa8f7e917d2"
    ):
        raise RuntimeError("pipeline source drift")
    body = textwrap.dedent(inspect.getsource(Runner.run))
    before = 'raise ValueError("open required checklist item")'
    assert body.count(before) == 1
    ns = dict(vars(pipeline))
    exec(
        compile(body.replace(before, "self.model.flag(reply)"), "<offline VS>", "exec"),
        ns,
    )
    return ns["run"]


class WarningRunner(Runner):
    run = isolated()


class Session(sqlite3.Connection):
    # Ledger uses contextlib.closing per query. Retain exactly one memory DB per execution.
    def close(self):
        pass


class Memory(Ledger):
    def __init__(self):
        self.c = sqlite3.connect(":memory:", factory=Session)
        self.c.execute(
            "CREATE TABLE stage(name TEXT,key TEXT,payload TEXT,PRIMARY KEY(name,key))"
        )

    def connect(self):
        return self.c

    def finish(self):
        sqlite3.Connection.close(self.c)


class Frozen:
    def __init__(self, cfg, text, expected, transform):
        self.config = cfg
        self.text = text
        self.expected = expected
        self.transform = transform
        self.calls = []
        self.warnings = []
        self.ledger = Memory()

    async def ask(self, stage, instruction, payload):
        assert stage == "structured" and not self.calls
        req = digest([asdict(self.config), stage, self.transform(instruction), payload])
        if req != self.expected:
            raise RuntimeError("request drift")
        self.calls.append(req)
        return json.loads(self.text)

    def flag(self, reply):
        self.warnings.extend(
            dict(
                index=i,
                code=r.status + "_CHECKLIST_ITEM",
                item=r.model_dump(mode="json"),
            )
            for i, r in enumerate(reply.requirements)
            if r.status != "SUPPORTED"
        )
        assert self.warnings and reply.diagnosis.decision == "ANSWER"


async def run(case, cfg, text, request, scope, transform=lambda x: x):
    assert scope in ("V0", "VS")
    case = BlindCase.model_validate(case)
    client = Frozen(cfg, text, request, transform)
    ledger = client.ledger
    try:
        runner = (Runner if scope == "V0" else WarningRunner)(client)
        try:
            rid, result = await runner.run(
                case, "structured", allow_edit=False, reread=False
            )
        except ValueError as e:
            assert len(client.calls) == 1
            return dict(
                action="ERROR",
                error=str(e).splitlines()[0],
                seal=None,
                warnings=client.warnings,
                diagnosis=None,
            )
        body = ledger.read("stage3_walker", rid)["data"]
        assert body == pipeline.Checklist.model_validate(json.loads(text)).model_dump(
            mode="json"
        )
        assert result == ledger.open_seal(rid, case)
        sealed = ledger.read("stage4_sealed", rid)
        assert sealed["data"]["diagnosis"] == body["diagnosis"]
        return dict(
            action=result.decision,
            error=None,
            seal=sealed["sha256"],
            warnings=client.warnings,
            diagnosis=body["diagnosis"],
        )
    finally:
        ledger.finish()


async def both(case, cfg, text, request, transform=lambda x: x):
    v, w = [await run(case, cfg, text, request, s, transform) for s in ("V0", "VS")]
    assert (v["error"] == GATE) == bool(w["warnings"])
    if not w["warnings"]:
        assert v == w
    return v, w
