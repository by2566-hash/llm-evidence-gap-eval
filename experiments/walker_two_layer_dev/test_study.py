"""Offline regression checks, including normal Runner entry and real archived actions."""
from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import study
from audit import Findings, to_actions


class Wire:
    def __init__(self, response):
        self.response = response
        self.bodies = []

    async def stream(self, config, body):
        self.bodies.append(body)
        response = self.response(body) if callable(self.response) else self.response
        yield {"choices": [{"delta": {"content": json.dumps(response)}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


def finding(p, **overrides):
    e = p.path.links[0]
    row = dict(index=0, node=e.node, span=e.span, anchor_kind="equivalent",
               anchor=e.quote, relation="supported", reason="Fixture judgment.")
    row.update(overrides)
    return row


class WalkerDevTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets = study.load_panel(study.ROOT)
        cls.by_name = {p.name: p for p in cls.packets}

    def test_fixed_inputs_and_labels(self):
        self.assertEqual(study.identity(self.packets), (study.HERE / "protocol.sha256").read_text().strip())
        self.assertEqual(len(self.by_name), 12)
        self.assertEqual(sum(p.keep for p in self.packets), 6)
        for group in ("date", "alias", "year", "entity"):
            left, right = [p for p in self.packets if p.group == group]
            self.assertEqual(left.path.graph, right.path.graph)
            self.assertEqual(left.case.question, right.case.question)
            self.assertEqual(left.case.sentences[1:], right.case.sentences[1:])
            self.assertEqual(left.path.links[0].value, right.path.links[0].value)
            self.assertNotEqual(left.case.sentences[0].text, right.case.sentences[0].text)

    def test_lexical_and_date_baselines(self):
        report = study.offline(self.packets)
        self.assertEqual((report["literal_on_full_span"]["correct_keep"],
                          report["literal_on_full_span"]["correct_revoke"]), (3, 3))
        self.assertEqual((report["literal_or_normalized_date"]["correct_keep"],
                          report["literal_or_normalized_date"]["correct_revoke"]), (5, 2))
        self.assertFalse(study.surface_or_date("1988-05-04", "In May 1988"))
        self.assertFalse(study.surface_or_date("1988-05-04", "4 May 1989"))
        self.assertFalse(study.literal("84", "184"))
        self.assertFalse(study.surface_or_date("1988-99-99", "That May in 1988"))

    def test_coverage_identity_anchor_and_consistency(self):
        p = self.by_name["date-a"]
        good = finding(p)
        for invalid in [[], [good, good], [finding(p, node="unknown")], [finding(p, span="P2.S1")],
                        [finding(p, anchor="outside quote")], [finding(p, anchor_kind="literal")],
                        [finding(p, anchor_kind="absent", anchor=None)]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                to_actions(p.path, Findings(findings=invalid))

    async def test_historical_baseline_through_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            for p in self.packets[:4]:
                wire = Wire({"actions": p.historical_actions})
                result = await study.run_one(p, "baseline", Path(tmp) / p.name, wire)
                self.assertEqual(len(wire.bodies), 1)
                self.assertEqual(wire.bodies[0]["messages"][0]["content"].split(".")[0],
                                 "Only remove or mark existing links as traps")
                self.assertEqual(set(json.loads(wire.bodies[0]["messages"][1]["content"])),
                                 {"question", "sentences", "path"})
                self.assertEqual(result["kept"], p.name != "archive-3")

    async def test_candidate_through_runner_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            for packet, relation, expected in [("date-a", "supported", True),
                                               ("date-b", "WRONG_ATTRIBUTE", False),
                                               ("alias-a", "supported", True)]:
                p = self.by_name[packet]
                wire = Wire({"findings": [finding(p, relation=relation)]})
                folder = Path(tmp) / p.name
                first = await study.run_one(p, "two_layer", folder, wire)
                second = await study.run_one(p, "two_layer", folder, wire)
                self.assertEqual((first["kept"], second["kept"]), (expected, expected))
                self.assertEqual(first["decision"], "ANSWER" if expected else "ABSTAIN")
                self.assertEqual(len(wire.bodies), 1)
                self.assertTrue(second["calls"][0]["cached"])
                self.assertEqual(set(json.loads(wire.bodies[0]["messages"][1]["content"])),
                                 {"question", "sentences", "path"})

    async def test_all_24_requests_use_same_inputs_in_each_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            for p in self.packets:
                # Transport simulation only. All links are deliberately revoked here.
                # This tests payload parity, indexing, persisted outputs and closure.
                findings = [dict(index=i, node=e.node, span=e.span, anchor_kind="absent",
                                 anchor=None, relation="insufficient", reason="Fixture response.")
                            for i, e in enumerate(p.path.links)]
                arms = [("baseline", {"actions": []}), ("two_layer", {"findings": findings})]
                payloads = []
                for arm, reply in arms:
                    wire = Wire(reply)
                    row = await study.run_one(p, arm, Path(tmp) / p.name / arm, wire)
                    self.assertEqual(row["kept"], arm == "baseline")
                    self.assertEqual(len(wire.bodies), 1)
                    payloads.append(wire.bodies[0]["messages"][1]["content"])
                self.assertEqual(*payloads)

    async def test_malformed_reply_remains_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = await study.run_one(self.by_name["date-a"], "two_layer", Path(tmp), Wire({"findings":[]}))
            self.assertIsNone(row["kept"])
            self.assertEqual(study.summarize([row])["error_positive"], 1)

    async def test_paired_run_resumes_and_budget_is_separate(self):
        packets = [self.by_name["date-a"], self.by_name["date-b"]]
        def respond(body):
            if "Audit every proposed" not in body["messages"][0]["content"]:
                return {"actions":[]}
            sentence = json.loads(body["messages"][1]["content"])["sentences"][0]["text"]
            p = packets[0] if "commissioned" in sentence else packets[1]
            relation = "supported" if p.keep else "WRONG_ATTRIBUTE"
            return {"findings": [finding(p, relation=relation)]}
        wire = Wire(respond)
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "ROOT", Path(tmp)), \
                patch.object(study, "HTTPTransport", return_value=wire), patch.object(study, "load_dotenv"), \
                patch.dict(study.os.environ, {study.CONFIG.key_env: "fixture"}), redirect_stdout(StringIO()):
            await study.live(packets, "fixture", Decimal("2"))
            await study.live(packets, "fixture", Decimal("2"))
            summary = json.loads((Path(tmp) / "runs/walker_two_layer_dev/fixture/summary.json").read_text())
            self.assertEqual(len(wire.bodies), 4)
            self.assertEqual(summary["paired"], {"both_correct":1, "candidate_win":1})
            self.assertEqual(summary["budget"]["unsettled"], 0)
