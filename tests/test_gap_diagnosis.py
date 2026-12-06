import json
import tempfile
import unittest

from src.closure import close
from src.contracts import BlindCase, Checked, Diagnosis, Link, Node, Span, digest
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

    def test_sylvester_gap_leakage_scrubs_rejected_and_revoked_candidates(self):
        sylvester = BlindCase(
            case_id="sylvester",
            question="What version of Latin was used in the era of the king who united the tribes in the 9th century?",
            sentences=(
                Span(id="P6.S5", text="Charlemagne (Karl der Große) united the tribes in the 9th century."),
                Span(id="P14.S1", text="The surname Sylvester originates from the Latin language."),
                Span(id="P15.S1", text="Medieval Latin was used in literature of the later period."),
                Span(id="P16.S1", text="Late Latin and Old Latin preceded later developments."),
            ),
        )
        n_lang = Node(id="lang", kind="LOOKUP", claim="Origin language of the surname Sylvester")
        n_king = Node(id="king", kind="LOOKUP", claim="King who united the tribes in the 9th century")
        n_ver = Node(
            id="version",
            kind="LOOKUP",
            claim="The version of Latin used in the era of Charlemagne was Medieval Latin.",
            evidence_needed="A source naming the version of Latin used in Charlemagne's era (e.g., Medieval Latin, Late Latin).",
            requires=("lang", "king"),
        )
        n_root = Node(
            id="root",
            kind="AND",
            claim="Version of Latin used in that king's era",
            children=("lang", "king", "version"),
            result_from="version",
        )
        links = (
            Link(node="lang", verdict="SUPPORTS", value="Latin", span="P14.S1", quote="Latin"),
            Link(
                node="king",
                verdict="SUPPORTS",
                value="Charlemagne (Karl der Große)",
                span="P6.S5",
                quote="Charlemagne (Karl der Große)",
            ),
            Link(
                node="version",
                verdict="TRAP_REJECTED",
                trap="WRONG_ENTITY",
                value="Medieval Latin",
                span="P15.S1",
                quote="Medieval Latin",
                bindings={"lang": "Latin", "king": "Charlemagne (Karl der Große)"},
                target=True,
            ),
            Link(
                node="version",
                verdict="REFUTES",
                value="Old Latin",
                span="P16.S1",
                quote="Old Latin",
                bindings={"lang": "Latin", "king": "Charlemagne (Karl der Große)"},
            ),
        )
        d = close(
            sylvester,
            [path(n_lang, n_king, n_ver, n_root, links=links)],
            blocked_values=("Late Latin",),
        )
        self.assertEqual(d.decision, "ABSTAIN")
        rendered = json.dumps(d.model_dump(mode="json"), ensure_ascii=False)
        for leaked in ("Medieval Latin", "Late Latin", "Old Latin", "e.g."):
            self.assertNotIn(leaked, rendered)
        facts = {f.statement for f in d.gap_detail.known_facts}
        self.assertIn("Origin language of the surname Sylvester = Latin", facts)
        self.assertIn(
            "King who united the tribes in the 9th century = Charlemagne (Karl der Große)",
            facts,
        )

    def test_upstream_blocked_supports_value_is_scrubbed_from_gap(self):
        n_first = Node(id="first", kind="LOOKUP", claim="First unresolved entity")
        n_second = Node(
            id="second",
            kind="LOOKUP",
            claim="Attribute of LeakedEntity",
            evidence_needed="Source for LeakedEntity (e.g., LeakedValue)",
            requires=("first",),
        )
        blocked_link = Link(
            node="second",
            verdict="SUPPORTS",
            value="LeakedEntity",
            span="P1.S1",
            quote="Acorn was registered in 1998.",
            bindings={"first": "Missing"},
        )
        d = close(CASE, [path(n_first, n_second, links=(blocked_link,), root="second")])
        self.assertEqual(d.decision, "ABSTAIN")
        rendered = json.dumps(d.model_dump(mode="json"), ensure_ascii=False)
        self.assertNotIn("LeakedEntity", rendered)
        self.assertNotIn("LeakedValue", rendered)
        self.assertNotIn("e.g.", rendered)

    async def test_runner_revoke_scrubs_revoked_candidate_from_sealed_gap(self):
        revoked_link = update(
            E,
            value="LeakedGuess",
            span="P1.S1",
            quote="Acorn was registered in 1998.",
        )
        polluted_node = update(
            N,
            claim="Acorn registration year is LeakedGuess",
            evidence_needed="Source confirming LeakedGuess (e.g., LeakedGuess)",
        )
        polluted_path = path(polluted_node, links=(revoked_link,), root=N.id)

        class RevokeWire(FixtureTransport):
            async def stream(self, config, body):
                prompt = body["messages"][0]["content"]
                if prompt.startswith("List sufficient"):
                    value = {"paths": [polluted_path.graph.model_dump()]}
                elif prompt.startswith("Read the context"):
                    value = polluted_path.model_dump()
                elif prompt.startswith(("Revoke", "Only remove")):
                    value = {
                        "actions": [
                            {
                                "index": 0,
                                "node": N.id,
                                "span": "P1.S1",
                                "action": "REVOKE",
                                "reason": "wrong guess",
                            }
                        ]
                    }
                elif prompt.startswith("Read the original evidence"):
                    value = {"additions": []}
                else:
                    async for pkt in super().stream(config, body):
                        yield pkt
                    return
                self.bodies.append(body)
                from src.contracts import canonical

                yield {
                    "choices": [
                        {
                            "delta": {"content": canonical(value)},
                            "finish_reason": "stop",
                        }
                    ]
                }

        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(tmp)
            runner = Runner(Model(ledger, Config(model="fixture", release_tag="1"), RevokeWire()))
            rid, d = await runner.run(CASE, "combined", allow_edit=False)
            sealed = ledger.open_seal(rid, CASE)
            self.assertEqual(sealed, d)
            self.assertEqual(sealed.decision, "ABSTAIN")
            rendered = json.dumps(sealed.model_dump(mode="json"), ensure_ascii=False)
            self.assertNotIn("LeakedGuess", rendered)
            self.assertNotIn("e.g.", rendered)
