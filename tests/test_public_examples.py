"""Exercise policy and construction with invented evidence and no transport."""
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmark.demo import example
from benchmark.families import build_pool
from experiments.structured_convergence_2.scope import both
from src.contracts import BlindCase, digest
from src.model import Config
from src.pipeline import Runner


class PublicExamples(unittest.TestCase):
    def test_determinism_and_disjoint_outputs(self):
        with TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "a", Path(tmp) / "b"
            key, = build_pool([example()], left, "test")
            build_pool([example()], right, "test")
            for path in left.rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (right / path.relative_to(left)).read_bytes())
            cases = [json.loads(line) for line in (left / "blind/cases.jsonl").read_text().splitlines()]
            self.assertEqual(len(cases), 4)
            for case in cases:
                self.assertEqual(set(case), {"case_id", "question", "sentences"})
            pool = json.loads((left / "postseal/pools.jsonl").read_text())
            self.assertEqual(pool["case_id"], key["case_ids"]["incomplete"])
            self.assertEqual(len(pool["options"]), 4)
            self.assertNotIn("positive", pool)

    def test_repeated_passage_fails(self):
        bad = example()
        bad["units"][1] = bad["units"][2]
        bad["fixed_negatives"] = [3, 4, 5]
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "repeated candidate"):
            build_pool([bad], Path(tmp), "test")

    def test_warning_only_is_not_semantic_verification(self):
        asyncio.run(self.replay())

    async def replay(self):
        cfg = Config()
        case = BlindCase.model_validate({
            "case_id": "synthetic-gate", "question": "Is the archive open?",
            "sentences": [{"id": "P1.S1", "text": "The archive is closed today."}],
        })
        requests = []

        class Capture:
            config = cfg

            async def ask(self, stage, instruction, payload):
                requests.append(digest([asdict(cfg), stage, instruction, payload]))
                raise LookupError("captured")

        # Use the same prompt capture as the study, without calling the network.
        from experiments.structured_convergence_2.scope import Memory
        client = Capture()
        client.calls = []
        client.ledger = Memory()
        try:
            with self.assertRaisesRegex(LookupError, "captured"):
                await Runner(client).run(case, "structured", allow_edit=False, reread=False)
        finally:
            client.ledger.finish()
        request, = requests
        for answer in ("No", "Yes"):
            obj = dict(requirements=[dict(claim="The archive is open.", status="CONTRADICTED",
                                          citations=["P1.S1"])],
                       diagnosis=dict(decision="ANSWER", answer=answer, explanation="See the notice.",
                                      citations=["P1.S1"], gaps=[], gap_detail=None))
            v0, vs = await both(case, cfg, json.dumps(obj), request)
            self.assertEqual(v0["action"], "ERROR")
            self.assertEqual(vs["action"], "ANSWER")
            self.assertEqual(vs["warnings"][0]["code"], "CONTRADICTED_CHECKLIST_ITEM")
            self.assertEqual(vs["diagnosis"]["answer"], answer)
            obj["requirements"][0]["citations"] = ["P99.S1"]
            for result in await both(case, cfg, json.dumps(obj), request):
                self.assertEqual(result["action"], "ERROR")
                self.assertIsNone(result["seal"])
