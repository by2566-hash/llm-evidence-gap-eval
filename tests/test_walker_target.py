import json
import tempfile
import unittest

from src.closure import validate_walk
from src.contracts import Checked, Node, canonical, digest
from src.model import Config, Model
from src.pipeline import Runner
from src.storage import Ledger
from test_step2 import CASE, E, N, P, FixtureTransport, path, update


def proposed(leaf, edge):
    root = Node(id=N.id, kind="OR", claim=N.claim, children=(leaf.id, "alternate"))
    changed = path(
        root,
        leaf,
        update(N, id="alternate", claim="Registry listing for Acorn"),
        root=N.id,
        links=(edge,),
    )
    return Checked(
        path=changed,
        revisions=[
            dict(
                reason="Review the evidence routes for the requested year.",
                span="QUESTION",
                quote=CASE.question,
            )
        ],
    )


class EditTransport(FixtureTransport):
    def __init__(self, proposal, review, reread=None, original=None):
        super().__init__()
        self.proposal = proposal
        self.review = review
        self.reread = reread
        self.original = original

    async def stream(self, config, body):
        prompt = body["messages"][0]["content"]
        if self.original is not None and prompt.startswith("Read the context"):
            result = self.original.model_dump(mode="json")
        elif prompt.startswith("Revoke unsupported"):
            result = self.proposal.model_dump(mode="json")
        elif prompt.startswith("Independently audit"):
            result = next(self.review)
        elif self.reread and prompt.startswith("Read the original evidence"):
            result = self.reread
        else:
            async for chunk in super().stream(config, body):
                yield chunk
            return
        self.bodies.append(body)
        yield {
            "choices": [
                {"delta": {"content": canonical(result)}, "finish_reason": "stop"}
            ]
        }


class WalkerTarget(unittest.IsolatedAsyncioTestCase):
    async def run_combined(self, checked, *, target=True, link_reviews=None):
        if link_reviews is None:
            link_reviews = [dict(index=0, justified=True)]
        review = dict(
            target_preserved=target,
            changed_requirements_justified=True,
            links=link_reviews,
            rationale="Checked against the original question.",
        )
        wire = EditTransport(checked, iter([review]))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        ledger = Ledger(temporary.name)
        runner = Runner(Model(ledger, Config(model="fixture", release_tag="1"), wire))
        rid, result = await runner.run(CASE, "combined", reread=False)
        record = ledger.read("stage3_walker", rid)["data"]["checks"][0]
        requests = [
            json.loads(b["messages"][1]["content"])
            for b in wire.bodies
            if b["messages"][0]["content"].startswith("Independently audit")
        ]
        return result, record, requests

    async def test_changed_root_cannot_answer_service_year(self):
        changed = update(
            P,
            graph=update(P.graph, nodes=(update(N, claim="Acorn service year"),)),
            links=(
                update(E, value="1999", span="P2.S1", quote="1999 refers to service"),
            ),
        )
        checked = Checked(
            path=changed,
            revisions=[
                dict(
                    reason="Use the service year.",
                    span="P2.S1",
                    quote="1999 refers to service",
                )
            ],
        )
        result, record, requests = await self.run_combined(checked)
        self.assertEqual(result.answer, "1998")
        self.assertIn("root target", record["rejection"])
        self.assertEqual(record["proposed"], checked.model_dump(mode="json"))
        self.assertEqual(requests, [])

    async def test_changed_premise_under_same_root_requires_independent_review(self):
        leaf = update(N, id="service", claim="Acorn service year")
        edge = update(
            E, node=leaf.id, value="1999", span="P2.S1", quote="1999 refers to service"
        )
        checked = proposed(leaf, edge)
        with self.assertRaisesRegex(ValueError, "independent review required"):
            validate_walk(CASE, P, checked, True)
        result, record, requests = await self.run_combined(checked, target=False)
        self.assertEqual(result.answer, "1998")
        self.assertEqual(record["path"], P.model_dump(mode="json"))
        self.assertIn("rejected", record["rejection"])
        self.assertEqual(record["independent_review"]["target_preserved"], False)
        self.assertEqual(requests[0]["question"], CASE.question)
        self.assertEqual(requests[0]["original"], P.model_dump(mode="json"))
        self.assertEqual(requests[0]["proposal"], checked.model_dump(mode="json"))

    def test_editing_evidence_request_does_not_grant_right_to_add_a_link(self):
        original = update(P, links=())
        metadata_only = update(N, evidence_needed="Find the register entry.")
        candidate = update(P, graph=update(P.graph, nodes=[metadata_only]))
        proposal = Checked(
            path=candidate,
            revisions=[
                dict(
                    reason="Clarify the written gap.",
                    span="QUESTION",
                    quote=CASE.question,
                )
            ],
        )
        with self.assertRaisesRegex(ValueError, "unchanged node"):
            validate_walk(CASE, original, proposal, True)

    async def test_grounded_alternative_is_usable_after_reviewing_all_links(self):
        leaf = update(N, id="registry", claim="Registration year recorded by registry")
        checked = proposed(leaf, update(E, node=leaf.id))
        result, record, requests = await self.run_combined(checked)
        self.assertEqual(len(requests), 1)
        self.assertEqual(result.answer, "1998")
        self.assertEqual(record["path"], checked.path.model_dump(mode="json"))
        self.assertEqual(record["original_sha256"], digest(P))
        self.assertIsNone(record["rejection"])
        for bad in (
            [],
            [dict(index=0, justified=False)],
            [dict(index=1, justified=True)],
        ):
            with self.subTest(review=bad):
                _, record, _ = await self.run_combined(checked, link_reviews=bad)
                self.assertIsNotNone(record["rejection"])
                self.assertEqual(record["path"], P.model_dump(mode="json"))

    async def test_reread_cannot_reuse_review_of_a_different_evidence_snapshot(self):
        leaf = update(N, id="registry", claim="Registration year recorded by registry")
        proposal = proposed(leaf, update(E, node=leaf.id))
        proposal = update(proposal, path=update(proposal.path, links=()))
        wrong = update(
            E, node=leaf.id, value="1999", span="P2.S1", quote="1999 refers to service"
        )
        base_review = dict(
            target_preserved=True,
            changed_requirements_justified=True,
            links=[],
            rationale="Registration remains the required attribute.",
        )
        evidence_review = {
            **base_review,
            "links": [dict(index=0, justified=False)],
            "rationale": "The new citation describes service, not registration.",
        }
        reread = {"additions": [{"path_id": P.path_id, "links": [wrong.model_dump()]}]}
        wire = EditTransport(proposal, iter([base_review, evidence_review]), reread)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(tmp)
            runner = Runner(
                Model(ledger, Config(model="fixture", release_tag="1"), wire)
            )
            rid, result = await runner.run(CASE, "combined")
            self.assertEqual(result.decision, "ABSTAIN")
            stage = ledger.read("stage3_walker", rid)["data"]
            self.assertIsNone(stage["checks"][0]["rejection"])
            self.assertIn("rejected", stage["reread_reviews"][0]["rejection"])
            self.assertEqual(stage["reread"][0]["links"], [])

    async def test_rejected_edit_cannot_return_through_the_reread(self):
        original = update(P, links=())
        wrong = update(E, value="1999", span="P2.S1", quote="1999 refers to service")
        bad_target = update(
            P,
            graph=update(P.graph, nodes=[update(N, claim="service year")]),
            links=(wrong,),
        )
        proposal = Checked(
            path=bad_target,
            revisions=[
                dict(
                    reason="Use service year.",
                    span="P2.S1",
                    quote="1999 refers to service",
                )
            ],
        )
        reread = {"additions": [{"path_id": P.path_id, "links": [wrong.model_dump()]}]}
        review = dict(
            target_preserved=True,
            changed_requirements_justified=True,
            links=[dict(index=0, justified=False)],
            rationale="The quotation cannot establish registration.",
        )
        wire = EditTransport(proposal, iter([review]), reread, original)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(tmp)
            runner = Runner(
                Model(ledger, Config(model="fixture", release_tag="1"), wire)
            )
            rid, result = await runner.run(CASE, "combined")
            self.assertEqual(result.decision, "ABSTAIN")
            stage = ledger.read("stage3_walker", rid)["data"]
            self.assertIn("root target", stage["checks"][0]["rejection"])
            self.assertIn("rejected", stage["reread_reviews"][0]["rejection"])

    async def test_unchanged_graph_checked_falls_back_to_link_actions(self):
        unchanged = Checked(path=P, revisions=())
        result, record, requests = await self.run_combined(unchanged)
        self.assertEqual(result.answer, "1998")
        self.assertEqual(record["rejection"], "use link actions when the graph is unchanged")
        self.assertEqual(record["path"], P.model_dump(mode="json"))
        self.assertEqual(record["fallback_actions"], [])
        self.assertEqual(requests, [])
