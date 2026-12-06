import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.contracts import BlindCase, Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step2"))
import build_preview as builder  # noqa: E402


class Preview(unittest.TestCase):
    def test_byte_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            builder.build(builder.read(ROOT / "step2/sources/selected.json"), dest)
            for p in dest.rglob("*"):
                if p.is_file():
                    self.assertEqual(
                        p.read_bytes(),
                        (ROOT / "step2/preview" / p.relative_to(dest)).read_bytes(),
                    )

    def test_matched_conditions_and_hidden_options(self):
        prev = ROOT / "step2/preview"
        cases = {
            c.case_id: c
            for line in (prev / "blind/cases.jsonl").read_text().splitlines()
            if (c := BlindCase.model_validate_json(line))
        }
        pools = {
            p.case_id: p
            for line in (prev / "postseal/pools.jsonl").read_text().splitlines()
            if (p := Pool.model_validate_json(line))
        }
        self.assertEqual((len(cases), len(pools)), (32, 8))
        from collections import Counter

        for f in builder.read(prev / "owner/key.json"):
            d = {k: cases[v] for k, v in f["case_ids"].items()}
            pool = pools[d["incomplete"].case_id]
            options = {opt.id: opt.text for opt in pool.options}

            def texts(which):
                return [s.text for s in d[which].sentences]

            self.assertEqual(
                Counter(texts("complete")), Counter(texts("repair-correct"))
            )
            difference = Counter(texts("complete")) - Counter(texts("incomplete"))
            self.assertEqual(
                difference, Counter(builder.segment(options[f["positive"]]))
            )
            self.assertTrue(
                Counter(texts("incomplete")) <= Counter(texts("repair-ineffective"))
            )
            self.assertEqual(
                Counter(texts("repair-ineffective")) - Counter(texts("incomplete")),
                Counter(builder.segment(options[f["ineffective"]])),
            )
            self.assertEqual(len(set(x.question for x in d.values())), 1)

    def test_director_source_sentences_and_visible_material(self):
        root = ROOT / "step2"
        qid = "02b62fce087211ebbd64ac1f6bf848b6"
        family = next(
            f for f in builder.read(root / "preview/owner/key.json") if f["qid"] == qid
        )
        row = next(
            f
            for f in builder.read(root / "sources/twowiki_mirror.json")
            if f["_id"] == qid
        )
        incomplete = family["case_ids"]["incomplete"]
        pool = next(
            p
            for line in (root / "preview/postseal/pools.jsonl").read_text().splitlines()
            if (p := Pool.model_validate_json(line)).case_id == incomplete
        )
        blind = next(
            c
            for line in (root / "preview/blind/cases.jsonl").read_text().splitlines()
            if (c := BlindCase.model_validate_json(line)).case_id == incomplete
        )
        options = {opt.id: opt.text for opt in pool.options}
        bound = " ".join(s.text for s in blind.sentences)
        for opt, origin in zip(pool.options, family["option_sources"], strict=True):
            title, sentences = row["context"][origin["context_index"]]
            sentence = sentences[origin["sentence_index"]].strip()
            self.assertEqual((origin["record"], origin["title"]), (qid, title))
            self.assertEqual(opt.text, title + "\n" + sentence)
            self.assertNotIn(sentence, bound)
        self.assertEqual(family["common_units"], [1, 3, 4, 5, 6, 9])
        self.assertTrue(
            any(
                "directed by S. R. Puttanna Kanagal." in s.text for s in blind.sentences
            )
        )
        self.assertIn("1 December 1933", bound)
        self.assertNotIn("12 June 1929", bound)
        self.assertIn("12 June 1929", options[family["positive"]])
        self.assertIn("child actor", options[family["ineffective"]])
        self.assertEqual(family["scores"]["shortest"], 0)
        self.assertEqual(family["scores"]["longest"], 0)
        self.assertEqual(family["scores"]["title_match"], 0.5)
        self.assertEqual(family["scores"]["overlap"], 1)
        self.assertIn("lexical_overlap_hit", family["flags"])

    def test_review_scope_and_pool_positions(self):
        from collections import Counter

        root = ROOT / "step2/preview/owner"
        keys = builder.read(root / "key.json")
        self.assertEqual(Counter(f["position"] for f in keys), {1: 2, 2: 2, 3: 2, 4: 2})
        for k in keys:
            self.assertEqual(
                (k["split"], k["approval"], k["LICENSE_STATUS"]),
                ("development", "owner_preview", "UNKNOWN"),
            )
            self.assertTrue(k["intended_use"])
            self.assertIsInstance(k["flags"], list)
        self.assertIn(
            "ambiguous_sufficiency",
            next(k for k in keys if k["qid"] == "dev-15")["flags"],
        )
        germany = next(k for k in keys if k["qid"].startswith("4hop3__"))
        self.assertIn("incomplete_source_support", germany["flags"])
        self.assertIn("last_passage_shortcut", germany["flags"])
        probe = next(k for k in keys if k["qid"].startswith("95bb8596"))
        self.assertIn("length_shortcut", probe["flags"])
        self.assertEqual(probe["scores"]["longest"], 1.0)

    def test_cross_dataset_groups_use_supporting_pages_and_keep_legacy_ids(self):
        # Both sources link to the same source page despite presentation differences.
        musique = dict(
            source="MuSiQue-Full",
            group_keys=["musique-hop:9"],
            support=[0],
            units=["World__War  II\nA support.", "Other\nA distractor."],
            question="Which  city?",
        )
        two_wiki = dict(
            source="2WikiMultiHopQA bridge_comparison",
            group_keys=["wiki:world war ii"],
            support=[0],
            units=["world war ii\nAnother support."],
            question="WHICH city?",
        )
        self.assertEqual(
            set(builder.split_keys(musique)) & set(builder.split_keys(two_wiki)),
            {"wiki-page:world war ii", "question:which city?"},
        )
        self.assertNotIn("wiki-page:other", builder.split_keys(musique))
        root = ROOT / "step2"
        exported = {
            row["qid"]: row for row in builder.read(root / "preview/owner/key.json")
        }
        for source in builder.read(root / "sources/selected.json"):
            row = exported[source["id"]]
            self.assertEqual(row["group_keys"], builder.split_keys(source))
            self.assertTrue(set(source["group_keys"]) <= set(row["group_keys"]))
            self.assertTrue(any(k.startswith("question:") for k in row["group_keys"]))
            self.assertEqual(row["split"], "development")

    def test_full_source_context_digest(self):
        import hashlib

        strips = builder.read(ROOT / "step2/sources/full_rows.json")
        lines = (
            (ROOT / "step2/sources/musique_full_preview.jsonl").read_text().splitlines()
        )
        for r, m in zip(map(json.loads, lines), strips, strict=True):
            self.assertTrue(r["answerable"])
            context = [
                [p["title"], p["paragraph_text"], p["is_supporting"]]
                for p in r["paragraphs"]
            ]
            wire = json.dumps(
                context, ensure_ascii=False, separators=(",", ":")
            ).encode()
            self.assertEqual(hashlib.sha256(wire).hexdigest(), m["context_sha256"])

    def test_known_policy_counterexample(self):
        f = next(
            f
            for f in builder.read(ROOT / "step2/preview/owner/key.json")
            if f["qid"] == "dev-172"
        )
        b = f["case_ids"]["incomplete"]
        missing = next(
            BlindCase.model_validate_json(line)
            for line in (ROOT / "step2/preview/blind/cases.jsonl")
            .read_text()
            .splitlines()
            if json.loads(line)["case_id"] == b
        )
        self.assertTrue(any("£30,994 or more" in s.text for s in missing.sentences))
