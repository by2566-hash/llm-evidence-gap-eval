"""Join independent provenance, proxy and nonblind annotations. No original files written."""

from pathlib import Path
from collections import Counter
import json
import csv
import io
import sys

BASE = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((BASE / name).read_bytes())


def load(name):
    with (BASE / name).open() as stream:
        return list(csv.DictReader(stream))


def check():
    source = read("verifier/recheck.json")
    second = read("run_c/audit.json")
    annot = load("run_a/reasoning.csv")
    by = {x["position"]: x for x in annot}
    assert len(by) == len(annot) == 150
    records = source["test"]["rows"]
    for row, alt in zip(records, second["test"], strict=True):
        assert all(row[k] == alt[k] for k in ("family", "strict", "oracle_cached"))
        assert row["effective_selection"] == alt["selected_positive"]
        for key, col in [("static", "static_S"), ("oracle", "positive_H")]:
            assert (
                row[key] == alt[col]["joint"] and row[key + "_key"] == alt[col]["key"]
            )
    assert sum(x["spans"] for x in second["test"]) == 371
    assert sum(x["mapped_ids_changed"] for x in second["test"]) == 348
    assert sum(x["actual_cached"] for x in second["test"] if x["strict"]) == 9
    assert sum(x["oracle_cached"] for x in records) == 12
    assert all(x["effective_selection"] for x in records if x["strict"])
    for group, sums in source["e10"]["stats"].items():
        alt = second["e10"][group[:-1] + "_" + group[-1]]
        assert sums["jointly_valid"] == alt["valid_pairs"]
        assert sums["both_answer"] == alt["answer_pairs"]
        for key, col in [("structured", "S"), ("answerer", "H")]:
            assert all(
                sums[key][k] == alt[col][k] for k in ("proxy", "actions", "tokens")
            )
        assert alt["S_only"] == 0
    pairs = source["e10"]["paired_positions"]
    assert len({r["structured"]["payload"] for r in pairs}) == 6
    assert len({r["structured"]["case_sha"] for r in pairs}) == 6
    rows = []
    for r in pairs:
        out = {k: r[k] for k in ("model", "arm", "family", "rep")}
        out["case_sha"] = r["structured"]["case_sha"]
        out["visible_sha"] = r["structured"]["payload"]
        out["same_diagnosis"] = (
            r["structured"]["raw_diag_sha"] == r["answerer"]["raw_diag_sha"]
        )
        for stage, tag in [("answerer", "H"), ("structured", "S")]:
            a = by[
                "{model}/round-{rep}/{family}/".format(**r)
                + stage
                + "/effective/"
                + r["arm"]
            ]
            c = r[stage]
            assert a["case_sha"] == c["case_sha"] and a["action"] == c["action"]
            assert (
                a["raw_sha"] == c["raw_output_sha"]
                and a["diagnosis_sha"] == c["raw_diag_sha"]
            )
            out[tag + "_line"] = int(a["record_line"])
            for k in ("action", "tokens", "proxy", "raw_proxy", "includes_refs"):
                out[tag + "_" + k] = c[k]
            out[tag + "_nonblind_raw_joint"] = (
                a["raw_correct"] == a["raw_citations_support_value"] == "yes"
            )
            out[tag + "_nonblind_delivered_joint"] = (
                out[tag + "_nonblind_raw_joint"] and c["action"] == "ANSWER"
            )
        out["S_statuses"] = "|".join(r["structured"]["statuses"])
        out["S_error"] = r["structured"]["error"]
        rows.append(out)
    blocks = [r for r in rows if r["S_error"]]
    assert len(blocks) == 41 and Counter(r["family"] for r in blocks) == {
        2: 12,
        3: 6,
        4: 12,
        5: 11,
    }
    assert sum(r["S_includes_refs"] for r in blocks) == 37
    assert sum(r["S_raw_proxy"] for r in blocks) == 25
    assert sum(r["S_nonblind_raw_joint"] for r in blocks) == 37
    assert sum(r["S_nonblind_delivered_joint"] for r in rows) == 19
    assert sum(r["H_nonblind_delivered_joint"] for r in rows) == 62
    assert not any(
        r["S_nonblind_delivered_joint"] and not r["H_nonblind_delivered_joint"]
        for r in rows
    )
    assert any(
        r["S_line"] == 93 and r["H_line"] == 52 and r["same_diagnosis"] for r in blocks
    )
    assert all(
        r["H_proxy"] for r in blocks if r["arm"] == "A" and r["S_statuses"] == "UNKNOWN"
    )
    # Does repairing the gate yield anything unique relative to the other strategy?
    assert sum(r["S_raw_proxy"] for r in rows) == 37
    assert sum(r["H_proxy"] for r in rows) == 48
    assert all(r["H_proxy"] for r in rows if r["S_raw_proxy"])
    assert sorted((r["H_line"], r["S_line"]) for r in rows if r["same_diagnosis"]) == [
        (52, 93),
        (197, 282),
    ]
    assert sorted(
        r["S_line"]
        for r in rows
        if r["arm"] == "A"
        and r["S_nonblind_raw_joint"]
        and not r["H_nonblind_raw_joint"]
    ) == [229]
    assert sum(r["S_tokens"] for r in rows if r["arm"] == "A") == 40113
    assert sum(r["H_tokens"] for r in rows if r["arm"] == "A") == 28080
    x = load("supplement/owner_crosswalk.csv")
    assert {r["position"] for r in x} == {
        k for k, z in by.items() if z["validation"] == "open required checklist item"
    }
    assert all(r["case_diagnosis_checks"] for r in x)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    sys.stdout.write(out.getvalue())


if __name__ == "__main__":
    assert __debug__
    check()
