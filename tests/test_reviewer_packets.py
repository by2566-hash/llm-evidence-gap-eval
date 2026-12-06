import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from step2.build_reviewer_packets import HERE, TARGETS, make_packets


def csv_rows(handle, name):
    return list(csv.DictReader(io.StringIO(handle.read(name).decode("utf-8-sig"))))


class HumanReviewPackets(unittest.TestCase):
    def test_first_pass_public_boundary_and_followup_mapping(self):
        keys = {
            f["qid"]: f
            for f in json.loads((HERE / "preview/owner/key.json").read_text())
        }
        cases = {
            r["case_id"]: r
            for r in map(
                json.loads,
                (HERE / "preview/blind/cases.jsonl").read_text().splitlines(),
            )
        }
        pools = {
            r["case_id"]: r
            for r in map(
                json.loads,
                (HERE / "preview/postseal/pools.jsonl").read_text().splitlines(),
            )
        }
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            make_packets(HERE / "preview", out)
            with zipfile.ZipFile(out / "C_hold_followups.zip") as hold:
                mapping = csv_rows(hold, "crosswalk.csv")
                hashes = {
                    r["filename"]: r["sha256"]
                    for r in csv_rows(hold, "package_hashes.csv")
                }

                def rows(reviewer, phase):
                    return [
                        r
                        for r in mapping
                        if r["reviewer"] == reviewer and r["phase"] == phase
                    ]

                for phase in ("first_pass", "selection", "variants"):
                    self.assertNotEqual(
                        [r["case_id"] for r in rows("A", phase)],
                        [r["case_id"] for r in rows("B", phase)],
                    )
                all_aliases = {r["review_id"] for r in mapping if r["reviewer"] == "A"}
                self.assertFalse(
                    all_aliases
                    & {r["review_id"] for r in mapping if r["reviewer"] == "B"}
                )
                for reviewer in ("A", "B"):
                    for phase in ("first_pass", "selection", "variants"):
                        name = f"{reviewer}_{phase}.zip"
                        if phase == "first_pass":
                            self.assertNotIn(name, hold.namelist())
                            raw = (out / name).read_bytes()
                        else:
                            self.assertFalse((out / name).exists())
                            raw = hold.read(name)
                        self.assertEqual(hashlib.sha256(raw).hexdigest(), hashes[name])
                        with zipfile.ZipFile(io.BytesIO(raw)) as review:
                            content = (
                                "options.md" if phase == "selection" else "materials.md"
                            )
                            self.assertEqual(
                                set(review.namelist()),
                                {content, "README.txt", "ratings.csv"},
                            )
                            body = review.read(content).decode()
                            form = csv_rows(review, "ratings.csv")
                            self.assertEqual(
                                {r["review_id"] for r in form},
                                {r["review_id"] for r in rows(reviewer, phase)},
                            )
                            self.assertEqual(len(form), 9 if phase == "variants" else 3)
                            self.assertTrue(
                                all(
                                    not any(
                                        v
                                        for k, v in row.items()
                                        if k not in {"review_id", "material_reference"}
                                    )
                                    for row in form
                                )
                            )
                            self.assertTrue(all(q not in body for q in TARGETS))
                            self.assertFalse(any(cid in body for cid in cases))
                            for row in rows(reviewer, phase):
                                source = cases[row["case_id"]]
                                self.assertIn(source["question"], body)
                                if phase == "selection":
                                    opts = pools[row["case_id"]]["options"]
                                    self.assertEqual(
                                        [row[slot] for slot in "ABCD"],
                                        [o["id"] for o in opts],
                                    )
                                    self.assertTrue(
                                        all(o["text"] in body for o in opts)
                                    )
                                    first_alias = next(
                                        r["review_id"]
                                        for r in rows(reviewer, "first_pass")
                                        if r["qid"] == row["qid"]
                                    )
                                    self.assertEqual(row["review_id"], first_alias)
                                elif phase == "first_pass":
                                    self.assertEqual(row["condition"], "incomplete")
                                    self.assertTrue(
                                        all(
                                            s["text"] in body
                                            for s in source["sentences"]
                                        )
                                    )
                                    self.assertFalse(
                                        any(
                                            o["text"] in body
                                            for o in pools[row["case_id"]]["options"]
                                        )
                                    )
                                self.assertEqual(
                                    keys[row["qid"]]["case_ids"][row["condition"]],
                                    row["case_id"],
                                )
                for reviewer in ("A", "B"):
                    for qid in TARGETS:
                        records = [
                            r
                            for r in mapping
                            if r["qid"] == qid
                            and r["reviewer"] == reviewer
                            and r["phase"] != "selection"
                        ]
                        self.assertEqual(
                            {r["condition"] for r in records},
                            set(keys[qid]["case_ids"]),
                        )
                self.assertTrue(
                    all(
                        not row["final_disposition"]
                        for row in csv_rows(hold, "adjudication.csv")
                    )
                )
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            make_packets(HERE / "preview", out)
            self.assertEqual(first, {p.name: p.read_bytes() for p in out.iterdir()})
