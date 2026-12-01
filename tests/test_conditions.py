import json
import tempfile
import unittest

from src.closure import close, validate_walk
from src.contracts import BlindCase, Checked, Diagnosis, Node, Pool, Span
from src.model import Config, Model
from src.pipeline import METHODS, Runner
from src.storage import Ledger
from test_step2 import CASE, D, E, N, P, FixtureTransport, path, update


class EvidenceFixture(FixtureTransport):
    """Conformance fixture whose answer follows presence of one exact register entry."""

    async def stream(self, config, body):
        prompt = body["messages"][0]["content"]
        data = json.loads(body["messages"][1]["content"])
        # Independently preserve the staged request boundary.
        if "sentences" not in data or prompt.startswith(
            ("List sufficient", "Pick the single")
        ):
            async for x in super().stream(config, body):
                yield x
            return
        self.bodies.append(body)
        support = next((s for s in data["sentences"] if s["text"] == E.quote), None)
        links = (
            []
            if not support
            else [update(E, span=support["id"]).model_dump(mode="json")]
        )
        if support:
            diagnosis = update(D, citations=[support["id"]])
        else:
            diagnosis = Diagnosis(
                decision="ABSTAIN",
                answer=None,
                citations=(),
                gaps=("registration year",),
                explanation="The register entry is missing.",
                gap_detail={
                    "known_facts": [],
                    "missing_relation": "Acorn's registration year",
                    "evidence_needed": "A dated entry registering Acorn",
                },
            )
        if prompt.startswith("Read the context"):
            reply = update(P, links=links)
        elif "open_gaps" in data:
            reply = {"additions": []}
        elif "path" in data:
            reply = {"actions": []}
        elif prompt.startswith("Ground each"):
            reply = {"links": links}
        elif prompt.startswith("Check each"):
            reply = {
                "requirements": [
                    {
                        "claim": "registration year",
                        "status": "SUPPORTED" if support else "UNKNOWN",
                        "citations": list(diagnosis.citations),
                    }
                ],
                "diagnosis": diagnosis.model_dump(mode="json"),
            }
        else:
            reply = diagnosis
        from src.contracts import canonical

        yield {
            "model": "fixture",
            "choices": [
                {"delta": {"content": canonical(reply)}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 5},
        }


class Conditions(unittest.IsolatedAsyncioTestCase):
    async def test_twenty_diagnoses_and_e2e_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(tmp)
            wire = EvidenceFixture()
            runner = Runner(
                Model(ledger, Config(model="fixture", release_tag="v1"), wire)
            )
            contexts = [
                [E.quote, "The office has closed."],
                ["The office has closed."],
                ["The office has closed.", E.quote],
                ["The office has closed.", "A branch opened in 1999."],
            ]
            for idx, texts in enumerate(contexts):
                case = BlindCase(
                    case_id=str(idx),
                    question=CASE.question,
                    sentences=[
                        Span(id=f"P{i + 1}.S1", text=s) for i, s in enumerate(texts)
                    ],
                )
                for method in METHODS:
                    rid, d = await runner.run(case, method)
                    self.assertEqual(
                        d.decision, ["ANSWER", "ABSTAIN", "ANSWER", "ABSTAIN"][idx]
                    )
                    if method == "combined" and idx == 1:
                        pool = Pool(
                            case_id=case.case_id,
                            options=[
                                {"id": str(i), "text": s}
                                for i, s in enumerate(
                                    (E.quote, "Other A", "Other B", "Other C")
                                )
                            ],
                        )
                        _, recovered = await runner.repair(rid, case, lambda: pool)
                        self.assertEqual(
                            (recovered.answer, recovered.citations),
                            ("1998", ("P2.S1",)),
                        )

    def test_structural_arm_cannot_grow_an_unchanged_leaf(self):
        for edit in [False, True]:
            with self.assertRaises(ValueError):
                validate_walk(CASE, update(P, links=[]), Checked(path=P), edit)

    def test_comparison_date_and_tie(self):
        c = BlindCase(
            case_id="z",
            question="Who is older, Alice or Bob?",
            sentences=(
                Span(id="P1.S1", text="Alice was born on June 3, 1990."),
                Span(id="P2.S1", text="Bob was born on May 3, 1990."),
            ),
        )
        compare = Node(
            id="root",
            kind="DERIVE",
            claim="older person",
            children=("x", "b"),
            op="earlier",
            labels=("Alice", "Bob"),
        )
        edges = [
            update(E, value="1990-06-03", quote="June 3, 1990"),
            update(E, node="b", value="1990-05-03", quote="May 3, 1990", span="P2.S1"),
        ]
        g = path(N, update(N, id="b"), compare, links=edges)
        self.assertEqual(close(c, [g]).answer, "Bob")
        self.assertEqual(
            close(
                c, [update(g, links=[edges[0], update(edges[1], value=edges[0].value)])]
            ).decision,
            "ABSTAIN",
        )
