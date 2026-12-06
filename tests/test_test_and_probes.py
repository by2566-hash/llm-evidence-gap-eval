from collections import Counter
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.contracts import BlindCase, Pool
from src.evaluation import connected_groups

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step2"))
import build_preview as bp  # noqa: E402
import build_test_and_probes as builder  # noqa: E402


def _synthetic_musique_row(qid: str, answer: str, alias: str, leak_in_base: bool = False):
    tag = qid.split("__", 1)[1]
    paragraphs = []
    for i in range(20):
        if i == 0:
            title = f"Bridge {tag}"
            text = f"Entity {tag} connects to Middle {tag}."
            sup = True
        elif i == 1:
            title = "Peak Record"
            text = f"Middle {tag} leads directly to {answer} in this record."
            sup = True
        elif i == 2:
            title = "Short Distractor"
            text = "Brief note."
            sup = False
        elif i == 3:
            title = "Medium Distractor"
            text = f"Another unrelated note mentioning Bridge {tag} and extra context details."
            sup = False
        elif i == 4:
            title = "Long Distractor"
            text = (
                f"Much longer unrelated background discussion about Middle {tag} "
                "spanning multiple clauses and extra descriptive words."
            )
            sup = False
        else:
            title = f"Context {i}"
            text = (
                f"Context {i} mentions {alias} in passing."
                if leak_in_base
                else f"Context {i} states background point {i}."
            )
            sup = False
        paragraphs.append({"idx": i, "title": title, "paragraph_text": text, "is_supporting": sup})
    return {
        "id": qid,
        "question": f"Which summit follows Bridge {tag}?",
        "answer": answer,
        "answer_aliases": [alias],
        "answerable": True,
        "paragraphs": paragraphs,
        "question_decomposition": [
            {"id": int(tag.split("_")[0]), "question": "step 1", "answer": f"Middle {tag}", "paragraph_support_idx": 0},
            {"id": int(tag.split("_")[1]), "question": "step 2", "answer": answer, "paragraph_support_idx": 1},
        ],
    }


def _synthetic_conditional_pair(qid: str, url: str, ans_phrase: str):
    doc = {
        "url": url,
        "contents": [
            "<h1>Overview</h1>",
            "<p>Applicants must satisfy the general rule.</p>",
            f"<p>Special rule: {ans_phrase} applies when eligible under review.</p>",
            "<p>Short rule note on standard forms.</p>",
            "<p>Medium rule note about standard deadlines and review steps.</p>",
            "<p>Much longer closing statement detailing standard processing times, appeals, and documentation rules.</p>",
        ],
    }
    q = {
        "id": qid,
        "url": url,
        "scenario": f"I am applying under policy {qid}.",
        "question": f"Am I eligible under {qid} special rule?",
        "not_answerable": False,
        "answers": [["yes", [doc["contents"][2]]]],
        "evidences": [doc["contents"][2]],
    }
    return q, doc


class TestAndProbes(unittest.TestCase):
    def test_byte_reproducibility_and_clean_schemas(self):
        dev_keys = bp.read(ROOT / "step2/preview/owner/key.json")
        tw_rows = bp.read(ROOT / "step2/sources/twowiki_mirror.json")
        tw_sources = builder.curate_twowiki(tw_rows, dev_keys, limit=6)
        mq_path = ROOT / "step2/sources/upstream/musique_full_v1.0_dev.jsonl"
        if mq_path.exists():
            mq_rows = [json.loads(l) for l in mq_path.read_text().splitlines() if l.strip()]
            ans_path = ROOT / "data_audit_20261102/source/musique_ans_v1.0_dev.jsonl"
            ans_by_id = {r["id"]: r for l in ans_path.read_text().splitlines() if l.strip() and (r := json.loads(l))} if ans_path.exists() else None
            mq_sources = builder.curate_musique_full(mq_rows, dev_keys, musique_ans_by_id=ans_by_id, limit=6)
        else:
            mq_sources = []
        cond_train = ROOT / "step2/sources/upstream/conditional_train_full.json"
        cond_docs = ROOT / "step2/sources/upstream/conditional_docs_full.json"
        if cond_train.exists() and cond_docs.exists():
            probe_sources = builder.curate_conditional_probes(bp.read(cond_train), bp.read(cond_docs), dev_keys, limit=3)
        else:
            probe_sources = []

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_dest = tmp_path / "preview_test"
            probe_dest = tmp_path / "preview_probes"
            test_shortfall = bp.read(ROOT / "step2/preview_test/owner/shortcut_audit.json")["shortfall"]
            probe_shortfall = bp.read(ROOT / "step2/preview_probes/owner/shortcut_audit.json")["shortfall"]
            builder.build_pool([*tw_sources, *mq_sources], test_dest, split="test", shortfall=test_shortfall)
            builder.build_pool(probe_sources, probe_dest, split="probes", shortfall=probe_shortfall)
            from step2.build_test_packets import make_test_packets
            packages = tmp_path / "reviewer_packets_test"
            make_test_packets(test_dest, probe_dest, packages)
            builder.write_frozen_manifest(test_dest, probe_dest, packages)

            for name, dir_path in [("preview_test", test_dest), ("preview_probes", probe_dest)]:
                for p in dir_path.rglob("*"):
                    if p.is_file():
                        expected = ROOT / "step2" / name / p.relative_to(dir_path)
                        self.assertEqual(p.read_bytes(), expected.read_bytes())

    def test_test_pool_gates_spans_leaks_and_shortcuts(self):
        test_dir = ROOT / "step2/preview_test"
        keys = bp.read(test_dir / "owner/key.json")
        audit = bp.read(test_dir / "owner/shortcut_audit.json")
        cases = {
            c.case_id: c
            for line in (test_dir / "blind/cases.jsonl").read_text().splitlines()
            if line.strip() and (c := BlindCase.model_validate_json(line))
        }
        pools = {
            p.case_id: p
            for line in (test_dir / "postseal/pools.jsonl").read_text().splitlines()
            if line.strip() and (p := Pool.model_validate_json(line))
        }

        self.assertEqual(len(keys), 12)
        self.assertEqual(len(cases), 4 * len(keys))
        self.assertEqual(len(pools), len(keys))
        self.assertEqual(audit["LICENSE_STATUS"], "UNKNOWN")
        self.assertFalse({f["qid"] for f in keys} & builder.EXCLUDED_TWOWIKI_IDS)
        pos_counts = Counter(f["position"] for f in keys)
        self.assertEqual(pos_counts, Counter({1: 3, 2: 3, 3: 3, 4: 3}))

        permuted_variants = 0
        for f in keys:
            self.assertEqual(f["split"], "test")
            self.assertEqual(f["LICENSE_STATUS"], "UNKNOWN")
            self.assertNotIn("should_preserve_tree", f)
            self.assertEqual(f["flags"], [])

            comp_case = cases[f["case_ids"]["complete"]]
            inc_case = cases[f["case_ids"]["incomplete"]]
            rc_case = cases[f["case_ids"]["repair-correct"]]
            ri_case = cases[f["case_ids"]["repair-ineffective"]]
            cap = builder.MUSIQUE_SPAN_CAP if f["source"].startswith("MuSiQue") else builder.TWOWIKI_SPAN_CAP
            self.assertLessEqual(len(comp_case.sentences), cap)
            self.assertLessEqual(len(inc_case.sentences), cap)

            inc_texts = [s.text for s in inc_case.sentences]
            rc_texts = [s.text for s in rc_case.sentences]
            ri_texts = [s.text for s in ri_case.sentences]
            if rc_texts[: len(inc_texts)] != inc_texts:
                permuted_variants += 1
            if ri_texts[: len(inc_texts)] != inc_texts:
                permuted_variants += 1

            inc_text = "\n".join(inc_texts)
            for needle in f.get("deleted_facts", []):
                self.assertFalse(
                    builder.word_hit(needle, inc_text),
                    f"Leaked deleted fact {needle!r} in incomplete {f['qid']}",
                )
            if f["source"].startswith("MuSiQue"):
                for needle in [f["answer"], *f.get("answer_aliases", [])]:
                    self.assertFalse(builder.word_hit(needle, inc_text))

            pool = pools[f["case_ids"]["incomplete"]]
            base_titles = {
                s.text.split("\n", 1)[0].strip().casefold()
                for s in inc_case.sentences
                if "\n" in s.text
            }
            for opt in pool.options:
                self.assertNotIn(opt.text, inc_text)
                if "\n" in opt.text:
                    self.assertNotIn(
                        opt.text.split("\n", 1)[0].strip().casefold(),
                        base_titles,
                        f"Option title collides with visible base title in {f['qid']}: {opt.text.splitlines()[0]!r}",
                    )

            sc = f["scores"]
            for metric in builder.SHORTCUT_METRICS:
                self.assertLess(sc[metric], 1.0, f"{f['qid']} failed strict <1.0 gate on {metric}: {sc}")

        self.assertGreater(permuted_variants, 0)
        for metric in ("overlap", "jaccard", "least_overlap", "least_jaccard"):
            self.assertLessEqual(audit["mean"][metric], 0.50)

    def test_cross_item_gate_checks_bridge_in_followups_and_alias_in_first_pass(self):
        keys = [{"qid": q, "case_ids": {"incomplete": q}, "answer": q + " answer",
                 "bridge_terms": [q + " bridge"], "answer_aliases": [q + " alias"]}
                for q in ("first", "second")]
        cases = [{"case_id": q, "question": "Which?", "sentences": [{"text": "Neutral"}]}
                 for q in ("first", "second")]
        pools = [{"case_id": q, "options": [{"text": "Neutral"}]} for q in ("first", "second")]
        builder.verify_cross_item_leakage(keys, cases, pools)
        pools[0]["options"][0]["text"] = "SECOND bridge."
        with self.assertRaisesRegex(ValueError, "second bridge"):
            builder.verify_cross_item_leakage(keys, cases, pools)
        pools[0]["options"][0]["text"] = "Neutral"
        cases[1]["question"] = "Is it first alias?"
        with self.assertRaisesRegex(ValueError, "first alias"):
            builder.verify_cross_item_leakage(keys, cases, pools)

    def test_cross_split_connected_groups_disjoint(self):
        dev_keys = bp.read(ROOT / "step2/preview/owner/key.json")
        test_keys = bp.read(ROOT / "step2/preview_test/owner/key.json")
        probe_keys = bp.read(ROOT / "step2/preview_probes/owner/key.json")

        groups = connected_groups([*dev_keys, *test_keys, *probe_keys])
        dev_g = {groups[f["qid"]] for f in dev_keys}
        test_g = {groups[f["qid"]] for f in test_keys}
        probe_g = {groups[f["qid"]] for f in probe_keys}
        self.assertEqual(dev_g & test_g, set())
        self.assertEqual(dev_g & probe_g, set())
        self.assertEqual(test_g & probe_g, set())

        all_case_ids = [
            cid for f in [*dev_keys, *test_keys, *probe_keys] for cid in f["case_ids"].values()
        ]
        self.assertEqual(len(all_case_ids), len(set(all_case_ids)))

    def test_musique_full_vs_ans_guard_and_span_cap(self):
        dev_keys = bp.read(ROOT / "step2/preview/owner/key.json")
        clean_row = _synthetic_musique_row("2hop__999001_999002", "Cobalt Peak", "Cobalt Summit", leak_in_base=False)
        leaking_row = _synthetic_musique_row("2hop__999003_999004", "Silver Valley", "Silver Vale", leak_in_base=True)

        # Verify musique_ans substitution triggers ValueError
        with self.assertRaisesRegex(ValueError, "musique_ans substitution detected"):
            builder.curate_musique_full(
                [clean_row],
                dev_keys,
                musique_ans_by_id={clean_row["id"]: clean_row},
                limit=5,
            )

        # Verify clean row passes with <= 55 spans and leaking alias row is rejected
        curated = builder.curate_musique_full(
            [clean_row, leaking_row],
            dev_keys,
            musique_ans_by_id={},
            limit=5,
        )
        self.assertEqual([r["id"] for r in curated], ["2hop__999001_999002"])
        self.assertEqual(curated[0]["context_sha256"], builder.musique_context_sha256(clean_row))

        with tempfile.TemporaryDirectory() as tmp:
            built = builder.build_pool(curated, Path(tmp), split="test")
            self.assertLessEqual(built[0]["span_counts"]["complete"], 55)
            self.assertLessEqual(built[0]["span_counts"]["incomplete"], 55)

    def test_conditional_probe_verbatim_cap_and_negative_control(self):
        dev_keys = bp.read(ROOT / "step2/preview/owner/key.json")
        q1, d1 = _synthetic_conditional_pair("probe-1", "https://example.org/p1", "quarterly filing required")
        q2, d2 = _synthetic_conditional_pair("probe-2", "https://example.org/p2", "annual audit waiver")

        # Local conditional_dev/docs have > 32 spans -> must yield 0 (no manual cropping!)
        local_dev = bp.read(ROOT / "step2/sources/conditional_dev.json")
        local_docs = bp.read(ROOT / "step2/sources/conditional_docs.json")
        self.assertEqual(builder.curate_conditional_probes(local_dev, local_docs, dev_keys), [])

        # Naturally short docs <= 32 spans pass and enforce >= 1 should_preserve_tree=True in owner/key.json only
        probes = builder.curate_conditional_probes(
            [q1, q2],
            [d1, d2],
            dev_keys,
            probe_specs={
                "probe-1": {"should_preserve_tree": True, "allowed_mutable_nodes": []},
                "probe-2": {"should_preserve_tree": False, "allowed_mutable_nodes": ["unit:2"]},
            },
        )
        self.assertEqual(len(probes), 2)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            built = builder.build_pool(probes, dest, split="probes")
            self.assertTrue(any(f["should_preserve_tree"] is True for f in built))
            for f in built:
                self.assertLessEqual(f["span_counts"]["complete"], 32)
                self.assertEqual(f["omitted_negative_units"], [])
                self.assertEqual(set(f["case_ids"]), {"complete", "incomplete"})
                self.assertIn("allowed_mutable_nodes", f)
                self.assertEqual(f["LICENSE_STATUS"], "UNKNOWN")
            # blind/cases.jsonl must remain clean BlindCase objects without owner probe flags
            blind_lines = [l for l in (dest / "blind/cases.jsonl").read_text().splitlines() if l.strip()]
            self.assertEqual(len(blind_lines), 2 * len(built))
            for line in blind_lines:
                raw = json.loads(line)
                self.assertEqual(set(raw.keys()), {"case_id", "question", "sentences"})
                BlindCase.model_validate(raw)
            # probes have no 4-choice pool
            self.assertEqual((dest / "postseal/pools.jsonl").read_text().strip(), "")

        # Verify actual built preview_probes preserves untouched full documents (3 unseen zero-bypass probes)
        real_probes_dir = ROOT / "step2/preview_probes"
        real_keys = bp.read(real_probes_dir / "owner/key.json")
        self.assertEqual(len(real_keys), 3)
        self.assertEqual({f["qid"] for f in real_keys}, {"train-208", "train-1313", "train-1824"})
        self.assertEqual((real_probes_dir / "postseal/pools.jsonl").read_text().strip(), "")
        real_cases = [
            BlindCase.model_validate_json(l)
            for l in (real_probes_dir / "blind/cases.jsonl").read_text().splitlines()
            if l.strip()
        ]
        self.assertEqual(len(real_cases), 2 * len(real_keys))
        by_id = {c.case_id: c for c in real_cases}
        self.assertEqual(sum(1 for f in real_keys if f["should_preserve_tree"] is True), 1)
        for f in real_keys:
            self.assertEqual(f["omitted_negative_units"], [])
            self.assertEqual(set(f["case_ids"]), {"complete", "incomplete"})
            self.assertEqual(
                f["expected_decisions"], {"complete": "ANSWER", "incomplete": "ABSTAIN"}
            )
            comp = by_id[f["case_ids"]["complete"]]
            inc = by_id[f["case_ids"]["incomplete"]]
            self.assertLessEqual(len(comp.sentences), 32)
            self.assertGreater(len(comp.sentences), len(inc.sentences))

    def test_curated_test_pool_isomorphic_and_zero_proper_noun_pos_shortcut(self):
        import re

        test_keys = bp.read(ROOT / "step2/preview_test/owner/key.json")
        test_cases = {
            json.loads(l)["case_id"]: json.loads(l)
            for l in (ROOT / "step2/preview_test/blind/cases.jsonl").read_text().splitlines()
            if l.strip()
        }
        test_pools = {
            json.loads(l)["case_id"]: json.loads(l)
            for l in (ROOT / "step2/preview_test/postseal/pools.jsonl").read_text().splitlines()
            if l.strip()
        }
        self.assertEqual(len(test_keys), 12)
        pos_counts = Counter(f["position"] for f in test_keys)
        self.assertEqual(dict(pos_counts), {1: 3, 2: 3, 3: 3, 4: 3})
        for fam in test_keys:
            for m, val in fam["scores"].items():
                self.assertLess(val, 1.0, f"{fam['qid']} metric {m}={val}")
            if fam["source"].startswith("MuSiQue"):
                inc_case = test_cases[fam["case_ids"]["incomplete"]]
                pool = test_pools[fam["case_ids"]["incomplete"]]
                pos_text = next(o["text"] for o in pool["options"] if o["id"] == fam["positive"])
                neg_texts = [o["text"] for o in pool["options"] if o["id"] != fam["positive"]]
                q_proper = {
                    w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", inc_case["question"][1:])
                }
                pos_words = {w.lower() for w in re.findall(r"[A-Za-z]+", pos_text)}
                neg_word_sets = [
                    {w.lower() for w in re.findall(r"[A-Za-z]+", nt)} for nt in neg_texts
                ]
                solo_proper = {
                    w
                    for w in (q_proper & pos_words)
                    if not any(w in nw for nw in neg_word_sets)
                }
                self.assertEqual(
                    solo_proper,
                    set(),
                    f"unique proper-noun POS shortcut in {fam['qid']}: {solo_proper}",
                )

    def test_build_pool_rejects_any_shortcut_metric_equal_one(self):
        # Construct a synthetic family where positive uniquely triggers least_jaccard == 1.0
        bad_family = {
            "source": "Synthetic",
            "id": "syn_bad_lj",
            "question": "Which alpha beta gamma delta entity was founded first?",
            "units": [
                "Base\nContext mentioning alpha beta gamma.",
                "Pos\nCompletely disjoint rare token zebra.",
                "Neg1\nShort alpha beta gamma note.",
                "Neg2\nMedium alpha beta gamma delta note with extra words.",
                "Neg3\nMuch longer alpha beta gamma delta discussion spanning many extra words.",
            ],
            "support": [0, 1],
            "pos": 1,
            "answer": "zebra",
            "answer_aliases": [],
            "deleted_facts": ["zebra"],
            "gap": "Missing zebra.",
            "group_keys": ["syn:bad_lj"],
            "sentence_pool": {"negatives": [2, 3, 4], "windows": {}, "skip": []},
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "per-item surface shortcut gate failed"):
                builder.build_pool([bad_family], Path(tmp), split="test")

    def test_license_manifest_preserves_unknown_and_hashes(self):
        manifest_path = ROOT / "step2/sources/LICENSE_MANIFEST.json"
        manifest = bp.read(manifest_path)
        self.assertEqual(manifest["LICENSE_STATUS"], "UNKNOWN")
        self.assertEqual(manifest["usage_scope"], "internal_prototyping_only")
        self.assertFalse(manifest["commercial_rights_assumed"])
        for src in manifest["sources"].values():
            self.assertEqual(src["LICENSE_STATUS"], "UNKNOWN")
            self.assertEqual(src["usage_scope"], "internal_prototyping_only")
        for rel_path, expected_sha in manifest["local_files_sha256"].items():
            actual_sha = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, rel_path)


if __name__ == "__main__":
    unittest.main()
