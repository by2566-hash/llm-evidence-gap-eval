import json
import tempfile
import unittest

from src.closure import close
from src.contracts import Diagnosis, Node, digest
from src.model import Config, Model
from src.pipeline import Runner, typed
from src.storage import Ledger
from test_step2 import CASE, E, N, P, FixtureTransport, path, update


def group(kind, *children, name="root"):
    return Node(
        id=name,
        kind=kind,
        claim="answer the original question",
        children=children,
        result_from=children[0] if kind == "AND" else None,
    )


class GapDiagnosisTests(unittest.IsolatedAsyncioTestCase):
    def test_partial_and_preserves_known_fact_and_citation(self):
        missing = update(
            N,
            id="permit",
            claim="Acorn permit validity",
            evidence_needed="Acorn's permit or a dated renewal",
        )
        d = close(CASE, [path(N, missing, group("AND", "x", "permit"), links=[E])])
        self.assertEqual(d.citations, ("P1.S1",))
        self.assertEqual(d.gap_detail.known_facts[0].citations, d.citations)
        self.assertIn("1998", d.gap_detail.known_facts[0].statement)
        self.assertEqual(d.gap_detail.missing_relation, missing.claim)
        self.assertEqual(d.gap_detail.evidence_needed, missing.evidence_needed)

    def test_alternatives_and_joint_requirements(self):
        a = update(N, id="a", claim="court authorization")
        b = update(N, id="b", claim="guardian consent")
        for kind in ("AND", "OR"):
            d = close(CASE, [path(a, b, group(kind, "a", "b"))])
            self.assertIn(f" {kind} ", d.gap_detail.missing_relation)
            self.assertIn(f" {kind} ", d.gap_detail.evidence_needed)
            self.assertEqual(d.gaps, (d.gap_detail.missing_relation,))

        # A is sufficient by itself, so the route demanding both A and B is redundant.
        redundant = group("AND", "a", "b", name="both")
        result = close(CASE, [path(a, b, redundant, group("OR", "both", "a"))])
        self.assertEqual(result.gap_detail.missing_relation, a.claim)

    def test_blocked_lookup_requests_first_binding_before_continuing(self):
        dependent = update(
            N, id="dependent", claim="director birth year", requires=["x"]
        )
        d = close(CASE, [path(N, dependent, root="dependent")])
        self.assertEqual(d.gap_detail.missing_relation, N.claim)
        self.assertIn("recheck", d.gap_detail.evidence_needed)
        self.assertIn("director birth year", d.gap_detail.evidence_needed)
        bound = close(CASE, [path(N, dependent, links=[E], root="dependent")])
        self.assertIn("1998", bound.gap_detail.missing_relation)

    def test_target_conflict_preserves_evidence_without_claiming_values_known(self):
        rival = update(N, id="other", claim="alternative route")
        other_edge = update(E, node="other", value="1999", span="P2.S1", quote="1999")
        for paths in (
            [P, path(rival, links=[other_edge], root="other", pid="second")],
            [path(N, rival, group("OR", "x", "other"), links=[E, other_edge])],
        ):
            d = close(CASE, paths)
            self.assertEqual(d.decision, "ABSTAIN")
            self.assertEqual(d.gap_detail.known_facts, ())
            self.assertEqual(d.citations, ("P1.S1", "P2.S1"))
            self.assertIn("1998", d.gap_detail.evidence_needed)
            self.assertIn("1999", d.gap_detail.evidence_needed)

    def test_independent_alternatives_stay_factored(self):
        leaves = [update(N, id=str(i), claim=f"condition {i}") for i in range(32)]
        pairs = [
            group("OR", str(i), str(i + 1), name=f"either{i}") for i in range(0, 32, 2)
        ]
        d = close(CASE, [path(*leaves, *pairs, group("AND", *(p.id for p in pairs)))])
        self.assertEqual(d.gap_detail.missing_relation.count(" OR "), 16)
        self.assertEqual(d.gap_detail.missing_relation.count(" AND "), 15)
        self.assertLess(len(d.gap_detail.missing_relation), 1700)

    async def test_selector_uses_verified_detail_and_reads_legacy_seals(self):
        missing = update(N, id="y", claim="date of issue")
        d = close(CASE, [path(N, missing, group("AND", "x", "y"), links=[E])])
        with tempfile.TemporaryDirectory() as temp:
            ledger = Ledger(temp)
            wire = FixtureTransport()
            runner = Runner(Model(ledger, Config(), wire))
            ledger.seal("new", CASE, "combined", d)
            old = d.model_dump(mode="json", exclude={"gap_detail"})
            ledger.write(
                "stage4_sealed",
                "old",
                {
                    "case_sha256": digest(CASE),
                    "method": "combined",
                    "diagnosis": old,
                },
            )
            self.assertIsNone(ledger.open_seal("old", CASE).gap_detail)

            def pool():
                return {
                    "case_id": CASE.case_id,
                    "options": [
                        {"id": str(i), "text": f"candidate {i}"} for i in range(4)
                    ],
                }

            for run, with_gap in (("new", True), ("new", False), ("old", True)):
                await runner.repair(run, CASE, pool, with_gap=with_gap)
            received = [
                json.loads(body["messages"][1]["content"])
                for body in wire.bodies
                if body["messages"][0]["content"].startswith("Pick the single")
            ]
            shown, hidden, legacy = received
            self.assertEqual(
                shown.pop("gap_explanation"), d.gap_detail.model_dump(mode="json")
            )
            self.assertEqual(shown, hidden)
            self.assertEqual(
                legacy["gap_explanation"]["explanation"], old["explanation"]
            )

        class OldWire:
            async def ask(self, *args):
                return old

        with self.assertRaisesRegex(ValueError, "three-part"):
            await typed(OldWire(), "direct", "Use the source", {}, Diagnosis)
