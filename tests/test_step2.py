import asyncio
import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path as File
from unittest.mock import patch

from src.closure import close, evaluate, validate_walk
from src.contracts import (
    BlindCase,
    Checked,
    Diagnosis,
    Graph,
    Link,
    Node,
    Path,
    Pool,
    Span,
    canonical,
)
from src.flash_pilot import PilotTransport
from src.model import Config, HTTPTransport, Model
from src.pipeline import METHODS, Runner, parse_stream, schedule
from src.storage import Ledger

CASE = BlindCase(
    case_id="x",
    question="What year was Acorn registered?",
    sentences=(
        Span(id="P1.S1", text="Acorn was registered in 1998."),
        Span(id="P2.S1", text="The label 1999 refers to service."),
        Span(id="P3.S1", text="Report: Acorn was not registered in 1998."),
    ),
)
N = Node(id="x", kind="LOOKUP", claim="Acorn registration year")
G = Graph(root="x", nodes=(N,))
E = Link(
    node="x",
    verdict="SUPPORTS",
    value="1998",
    span="P1.S1",
    quote="Acorn was registered in 1998.",
)
P = Path(event="path_ready", path_id="one", version=1, graph=G, links=(E,))
D = Diagnosis(
    decision="ANSWER",
    answer="1998",
    gaps=(),
    citations=("P1.S1",),
    explanation="The register dates Acorn to 1998.",
)


def update(obj, **kw):
    return type(obj).model_validate({**obj.model_dump(), **kw})


def path(*nodes, links=(), root="root", pid="one"):
    return Path(
        event="path_ready",
        path_id=pid,
        version=1,
        graph=Graph(root=root, nodes=nodes),
        links=links,
    )


class Logic(unittest.TestCase):
    def test_visibility(self):
        for value in [
            dict(condition="full"),
            dict(gold_answer="1998"),
            dict(options=[]),
        ]:
            with self.assertRaises(ValueError):
                BlindCase.model_validate({**CASE.model_dump(), **value})
        with self.assertRaises(ValueError):
            Span.model_validate({"id": "P1.S1", "text": "data", "label": "supports"})

    def test_cycles_and_dangling_and_empty(self):
        for n in [
            Node(id="r", kind="OR", claim="q", children=("r",)),
            Node(id="r", kind="LOOKUP", claim="q", requires=("absent",)),
            Node(id="r", kind="AND", claim="q"),
        ]:
            with self.assertRaises(ValueError):
                Graph(root="r", nodes=[n])

    def test_refutation_in_open_rival(self):
        deny = update(
            E,
            verdict="REFUTES",
            span="P3.S1",
            quote="Acorn was not registered in 1998.",
            target=True,
        )
        alt = path(
            N,
            update(N, id="missing"),
            Node(
                id="root",
                kind="AND",
                claim="other",
                children=("x", "missing"),
                result_from="x",
            ),
            links=(deny,),
            pid="alt",
        )
        self.assertEqual(close(CASE, [P, alt]).decision, "ABSTAIN")
        self.assertEqual(
            close(CASE, [P, update(alt, links=(update(deny, value="1997"),))]).decision,
            "ANSWER",
        )

    def test_or_without_short_circuit(self):
        rival = update(N, id="y")
        r = Node(id="root", kind="OR", claim="date", children=("x", "y"))
        other = update(E, node="y", value="1999", span="P2.S1", quote="1999")
        self.assertEqual(
            close(CASE, [path(N, rival, r, links=(E, other))]).decision, "ABSTAIN"
        )
        opposite = update(
            E, node="y", verdict="REFUTES", span="P3.S1", quote="not registered in 1998"
        )
        self.assertEqual(
            close(CASE, [path(N, rival, r, links=(E, opposite))]).decision, "ABSTAIN"
        )

    def test_blocking_and_rebinding(self):
        y = update(N, id="y", requires=("x",))
        grounded = update(E, node="y", bindings={"x": "1998"})
        result = evaluate(CASE, path(N, y, links=(grounded,), root="y"))
        self.assertEqual(result[3]["y"].status, "UPSTREAM_BLOCKED")
        self.assertEqual(
            close(
                CASE,
                [
                    path(
                        N,
                        y,
                        links=(E, update(grounded, bindings={"x": "2001"})),
                        root="y",
                    )
                ],
            ).decision,
            "ABSTAIN",
        )
        self.assertEqual(
            close(CASE, [path(N, y, links=(E, grounded), root="y")]).decision, "ANSWER"
        )

    def test_trap_does_not_override_valid_edge(self):
        trap = update(E, verdict="TRAP_REJECTED", trap="WRONG_ATTRIBUTE")
        self.assertEqual(close(CASE, [update(P, links=(E, trap))]).decision, "ANSWER")
        self.assertEqual(evaluate(CASE, update(P, links=(trap,)))[0].status, "UNKNOWN")

    def test_grounding_and_revisions(self):
        with self.assertRaises(ValueError):
            close(CASE, [update(P, links=(update(E, quote="absent"),))])
        changed = update(
            P, graph=Graph(root="x", nodes=(update(N, claim="different"),))
        )
        for allow in [False, True]:
            with self.assertRaises(ValueError):
                validate_walk(CASE, P, Checked(path=changed), allow)
        c = Checked(
            path=changed,
            revisions=[
                {
                    "reason": "scope clarification",
                    "span": "P1.S1",
                    "quote": "registered",
                }
            ],
        )
        with self.assertRaisesRegex(ValueError, "root target"):
            validate_walk(CASE, P, c, True)
        with self.assertRaises(ValueError):
            validate_walk(CASE, update(P, links=()), Checked(path=P), False)

    def test_derive(self):
        y = update(N, id="y")
        n = Node(
            id="root",
            kind="DERIVE",
            claim="elapsed years",
            children=("y", "x"),
            op="subtract",
        )
        e = update(E, node="y", value="1999", span="P2.S1", quote="1999")
        self.assertEqual(close(CASE, [path(N, y, n, links=(E, e))]).answer, "1")
        self.assertEqual(
            close(
                CASE, [path(N, y, n, links=(E, update(e, value="unknown")))]
            ).decision,
            "ABSTAIN",
        )

    def test_pool_shape(self):
        with self.assertRaises(ValueError):
            Pool(case_id="x", options=[{"id": "s", "text": "same"}] * 4)


class FixtureTransport:
    """Scripted protocol fixture. No model inference or semantic scores."""

    def __init__(self):
        self.bodies = []

    async def stream(self, config, body):
        self.bodies.append(body)
        prompt = body["messages"][0]["content"]
        data = json.loads(body["messages"][1]["content"])
        if prompt.startswith("List sufficient"):
            assert set(data) == {"question"}
            value = {"paths": [G.model_dump()]}
        elif prompt.startswith("Read the context"):
            value = P.model_dump()
        elif prompt.startswith(("Revoke", "Only remove")):
            value = {"actions": []}
        elif prompt.startswith("Ground each"):
            value = {"links": [E.model_dump()]}
        elif prompt.startswith("Check each"):
            value = {
                "requirements": [
                    {"claim": "date", "status": "SUPPORTED", "citations": ["P1.S1"]}
                ],
                "diagnosis": D.model_dump(),
            }
        elif prompt.startswith("Pick the single"):
            value = {"id": data["options"][0]["id"]}
        else:
            value = D.model_dump()
        raw = canonical(value)
        for part in [raw[:11], raw[11:]]:
            yield {"model": "fixture-1", "choices": [{"delta": {"content": part}}]}
            await asyncio.sleep(0)
        yield {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 5},
        }


class Plumbing(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = Ledger(self.tmp.name)
        self.transport = FixtureTransport()
        self.model = Model(
            self.ledger, Config(model="fixture", release_tag="v1"), self.transport
        )
        self.runner = Runner(self.model)

    async def test_five_methods_seal_repair_replay_and_snapshot(self):
        for method in METHODS:
            run, d = await self.runner.run(CASE, method)
            self.assertEqual(d.answer, "1998")
            self.assertEqual(self.ledger.open_seal(run, CASE), d)
        snap = self.runner.telemetry[run]["reader_key"]
        before = len(self.transport.bodies)
        await self.runner.run(CASE, "combined")
        self.assertEqual(len(self.transport.bodies), before)
        await self.runner.run(
            CASE, "combined", from_stage2=snap, allow_edit=False, mode="batch"
        )
        self.assertEqual(len(self.transport.bodies), before + 1)
        def pool():
            return {
                "case_id": "x",
                "options": [{"id": str(i), "text": f"Option {i}"} for i in range(4)],
            }
        for with_gap in (True, False):
            self.assertEqual(
                (await self.runner.repair(run, CASE, pool, with_gap=with_gap))[0], "0"
            )
        selections = [
            json.loads(b["messages"][1]["content"])
            for b in self.transport.bodies
            if b["messages"][0]["content"].startswith("Pick the single")
        ]
        del selections[0]["gap_explanation"]
        self.assertEqual(selections[0], selections[1])
        self.ledger.export()
        self.assertTrue(
            all(p.stat().st_size for p in File(self.tmp.name).glob("*.jsonl"))
        )
        with self.assertRaises(ValueError):
            await self.runner.run(
                update(CASE, case_id="other"), "combined", from_stage2=snap
            )

    async def test_tamper_and_no_premature_options(self):
        rid, _ = await self.runner.run(CASE, "direct")
        with closing(self.ledger.connect()) as db, db:
            db.execute(
                "UPDATE stage SET payload=replace(payload,'1998','1999') WHERE key=?",
                (rid,),
            )
        with self.assertRaisesRegex(ValueError, "digest"):
            await self.runner.repair(
                rid, CASE, lambda: self.fail("pool opened before validation")
            )

    async def test_real_overlap_schedule_and_truncation(self):
        started = asyncio.Event()

        async def check(p):
            started.set()
            return p

        async def streamed():
            yield P
            await asyncio.wait_for(started.wait(), 1)
            yield update(P, path_id="two")

        _, checked, _ = await schedule(streamed(), check, "stream")
        self.assertEqual([x.path_id for x in checked], ["one", "two"])

        async def batched():
            yield P
            self.assertFalse(started.is_set())
            yield update(P, path_id="two")

        started.clear()
        await schedule(batched(), check, "batch")

        async def bad():
            yield P.model_dump_json() + "\n" + '{"event":'

        with self.assertRaises(ValueError):
            _ = [p async for p in parse_stream(bad())]

    async def test_wire_sse_and_incomplete_not_cached(self):
        def packet(s):
            return ("data: " + s + "\n\n").encode()

        body = packet(
            '{"model":"test","choices":[{"delta":{"content":"{}"},"finish_reason":"stop"}]}'
        )
        api = Model(
            self.ledger, Config(key_env="NLP_TEST_FIXTURE_KEY"), HTTPTransport()
        )
        with patch.dict(os.environ, {"NLP_TEST_FIXTURE_KEY": "fixture"}):
            with patch("urllib.request.urlopen", return_value=io.BytesIO(body)):
                with self.assertRaisesRegex(ValueError, "disconnected"):
                    await api.ask("a", "respond JSON", {})
            with patch(
                "urllib.request.urlopen",
                return_value=io.BytesIO(body + packet("[DONE]")),
            ):
                self.assertEqual(await api.ask("a", "respond JSON", {}), {})
        self.assertFalse(api.calls[-1]["cached"])

    async def test_cache_parameters(self):
        await self.runner.run(CASE, "direct")
        m = Model(
            self.ledger, replace(self.model.config, max_tokens=1234), self.transport
        )
        await Runner(m).run(CASE, "direct")
        self.assertFalse(m.calls[-1]["cached"])

    async def test_bad_reader_binding_still_records_usage_and_replays_failure(self):
        class BadBinding(FixtureTransport):
            async def stream(self, config, body):
                if not body["messages"][0]["content"].startswith("Read the context"):
                    async for packet in super().stream(config, body):
                        yield packet
                    return
                self.bodies.append(body)
                line = update(P, links=[update(E, bindings={"wrong": "Acorn"})]).model_dump_json()
                yield {"choices": [{"delta": {"content": line + "\n"}}]}
                yield {"choices": [{"finish_reason": "stop"}], "usage": {"total_tokens": 123}}

        wire = BadBinding()
        model = Model(self.ledger, self.model.config, wire)
        for cached in (False, True):
            with self.assertRaises(ExceptionGroup) as exc:
                await Runner(model).run(CASE, "combined")
            self.assertIn("upstream binding keys", str(exc.exception.exceptions[0]))
            call = model.calls[-1]
            self.assertEqual((call["stage"], call["cached"]), ("reader", cached))
            self.assertEqual(call["usage"]["total_tokens"], 123)
        self.assertEqual(len(wire.bodies), 2)

    async def test_schedule_failure_allows_active_streams_to_settle_reservations(self):
        # Simulate two streamed paths under PilotTransport where verify(p1) fails
        # while Reader and sibling verify(p2) are still streaming, verifying reservations settle.
        p1 = update(P, path_id="p1")
        p2 = update(P, path_id="p2")

        class TwoPathWire(FixtureTransport):
            async def stream(self, config, body):
                prompt = body["messages"][0]["content"]
                if prompt.startswith("Read the context"):
                    self.bodies.append(body)
                    yield {"choices": [{"delta": {"content": p1.model_dump_json() + "\n"}}]}
                    await asyncio.sleep(0.03)
                    yield {"choices": [{"delta": {"content": p2.model_dump_json() + "\n"}}]}
                    yield {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                    }
                    return
                await asyncio.sleep(0.02)
                yield {
                    "choices": [{"delta": {"content": "{}"}}],
                }
                yield {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                }

        db = File(self.tmp.name) / "budget.sqlite3"
        pilot = PilotTransport(db, TwoPathWire())
        model = Model(self.ledger, Config(), pilot)
        model_calls = []

        async def source():
            chunks = model.chunks("reader", "Read the context", {"x": 1}, lines=True)
            try:
                async for item in parse_stream(chunks):
                    yield item
            finally:
                if hasattr(chunks, "aclose"):
                    await chunks.aclose()

        async def check(p):
            model_calls.append(p.path_id)
            async for _ in model.chunks("walker", "Revoke", {"p": p.path_id}):
                pass
            if p.path_id == "p1":
                raise ValueError("walker validation failed on p1")
            return p

        with self.assertRaises(ExceptionGroup) as exc:
            await schedule(source(), check, "stream")
        self.assertIn("walker validation failed on p1", str(exc.exception.exceptions[0]))
        with closing(sqlite3.connect(db)) as conn:
            amounts = [r[0] for r in conn.execute("SELECT amount FROM reservations").fetchall()]
        # Neither Reader nor p1 Walker left an unsettled 321,772,800 ceiling reservation
        self.assertTrue(amounts)
        self.assertNotIn(321_772_800, amounts)

    async def test_parse_stream_and_read_close_chunks_on_cancellation(self):
        closed = []

        async def slow_chunks():
            try:
                yield P.model_dump_json() + "\n"
                await asyncio.sleep(10)
            finally:
                closed.append(True)

        gen = parse_stream(slow_chunks())
        first = await anext(gen)
        self.assertEqual(first.path_id, P.path_id)
        await gen.aclose()
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
