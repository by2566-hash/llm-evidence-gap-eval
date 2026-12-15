"""All clients are offline. Temporary receipts are discarded after each check."""

import asyncio
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest
import live_dev as d


class Fixture:
    def __init__(self, missing=True):
        self.n = 0
        self.missing = missing

    async def stream(self, cfg, body):
        self.n += 1
        ins = body["messages"][0]["content"]
        payload = json.loads(body["messages"][1]["content"])
        assert set(payload) <= {
            "question",
            "sentences",
            "new_span_ids",
            "prior_hypothesis",
        }
        if "prior_hypothesis" in payload:
            assert payload["prior_hypothesis"] == "unverified relation"
        schema = json.loads(ins.rsplit(d.RULE, 1)[1])
        structured = "requirements" in schema["properties"]
        required = (schema["$defs"]["Diagnosis"] if structured else schema)["required"]
        data = dict(
            decision="ANSWER",
            answer="example",
            explanation="test",
            citations=["P1.S1"],
            gaps=[],
            gap_detail=None,
        )
        if self.missing:
            data.update(
                decision="ABSTAIN",
                answer=None,
                gaps=["unknown"],
                gap_detail=dict(
                    known_facts=[],
                    missing_relation="unverified relation",
                    evidence_needed="a source",
                ),
            )
        reply = {k: data[k] for k in required + ["gap_detail"]}
        if structured:
            reply = dict(
                requirements=[
                    dict(claim="example", status="SUPPORTED", citations=["P1.S1"])
                ],
                diagnosis=reply,
            )
        yield dict(
            model=cfg.model,
            choices=[dict(delta=dict(content=json.dumps(reply)), finish_reason="stop")],
            usage=dict(prompt_tokens=80, completion_tokens=60, total_tokens=140),
        )


class TestDev(unittest.TestCase):
    def test_replay_order_and_resume(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            f = Fixture()
            for _ in range(2):
                asyncio.run(
                    d.execute(
                        root,
                        "offline",
                        ["e10", "e13"],
                        Decimal("2"),
                        f,
                        ("flash",),
                        (1,),
                    )
                )
                self.assertEqual(f.n, 102)

            def records(study):
                return [
                    json.loads(s)
                    for s in (root / study / "records.jsonl").read_text().splitlines()
                ]

            self.assertTrue(
                all(r["answer_last"] == (r["arm"] == "B") for r in records("e10"))
            )
            self.assertTrue(
                all(r["gap_supplied"] == (r["arm"] == "G") for r in records("e13"))
            )
            self.assertEqual(d.sv.get_budget(root / "budget.sqlite3")[1], 0)

    def test_no_gap_reuses_v(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            f = Fixture(False)
            asyncio.run(
                d.execute(root, "offline", ["e13"], Decimal("2"), f, ("pro",), (1,))
            )
            self.assertEqual(f.n, 42)
            rows = [
                json.loads(s)
                for s in (root / "e13/records.jsonl").read_text().splitlines()
            ]
            self.assertEqual(sum(r["reused"] for r in rows), 12)
            for r in rows:
                if r["reused"]:
                    self.assertEqual(
                        (r["arm"], r["tokens"], r["policy_tokens"]), ("G", 0, 140)
                    )

    def test_cap_before_dispatch(self):
        with tempfile.TemporaryDirectory() as p:
            f = Fixture()
            with self.assertRaisesRegex(RuntimeError, "budget"):
                asyncio.run(
                    d.execute(
                        Path(p), "dry", ["e13"], Decimal("0.001"), f, ("pro",), (1,)
                    )
                )
            self.assertEqual(f.n, 0)
            self.assertFalse(list(Path(p).rglob("*.pending")))

    def test_single_changes(self):
        for _, base, pos, neg in d.pairs():
            self.assertEqual(pos.sentences[:-1], base.sentences)
            self.assertEqual(neg.sentences[:-1], base.sentences)
            for case in (pos, neg):
                prompt = d.BASE + " test"
                obj = case.visible()
                pi, pp = d.edit("answerer", "P", prompt, obj, None)
                self.assertEqual(prompt, pi)
                self.assertEqual(pp["sentences"][0], obj["sentences"][-1])
                self.assertEqual(pp["sentences"][1:], obj["sentences"][:-1])
                vi, vp = d.edit("answerer", "V", prompt, obj, None)
                gi, gp = d.edit("answerer", "G", prompt, obj, "hypothesis")
                self.assertEqual(vi, gi)
                self.assertEqual(gp, {**vp, "prior_hypothesis": "hypothesis"})
                self.assertEqual(vp, {**obj, "new_span_ids": [case.sentences[-1].id]})

    def test_original_guard(self):
        self.assertEqual(d.evaluate(None, ("x",), ["P1.S1"]), ("ERROR", False))
        answer = dict(decision="ANSWER", answer="x", citations=["P1.S1"])
        self.assertFalse(d.evaluate(answer, ("x",), ["P2.S1"])[1])
        self.assertTrue(d.evaluate(answer, ("x",), ["P1.S1"])[1])


if __name__ == "__main__":
    unittest.main()
