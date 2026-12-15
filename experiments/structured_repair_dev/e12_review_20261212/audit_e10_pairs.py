"""Offline linkage of original E10 records and existing nonblind annotations.
Uses no previous pair table, model client, runtime, or new semantic ratings.
Run with python3 -B audit_e10_pairs.py [--csv]. Outputs to stdout.
"""

import csv
from collections import Counter
from hashlib import sha256
from itertools import product
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "421fb2216b9eb834d90e6f7504d5963279f5c10a34870e2003ea5420e4145df5"
BASE = ROOT / "runs/structured_repair_dev" / PROTOCOL / "e10"
INPUTS = {
    BASE
    / "records.jsonl": "00adbb51b2331ccd72be73dbba601cc09cb348ac7389af7a0390866abf5ed33d",
    ROOT
    / "experiments/e13c_review_20261212/run_a/reasoning.csv": "45d9bb491a38331c14672ec6575b4486348de94f65a35ab4ae2d7cd8a6a6f139",
}


def digest(x):
    return sha256(
        json.dumps(
            x,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def linked_pairs():
    records, annotations = [p.read_bytes() for p in INPUTS]
    assert [sha256(x).hexdigest() for x in [records, annotations]] == list(
        INPUTS.values()
    )
    labels = list(csv.DictReader(io.StringIO(annotations.decode())))
    by_position = {r["position"]: r for r in labels}
    assert len(labels) == len(by_position) == 150 and len(records.splitlines()) == 288
    pairs = {}
    found = set()
    receipts = {}
    for line, text in enumerate(records.splitlines(), 1):
        r = json.loads(text)
        if r["variant"] != "effective":
            continue
        stage = r["stage"]
        role = {"answerer": "H", "structured": "S"}[stage]
        position = "{model}/round-{rep}/{family}/{stage}/{variant}/{arm}".format(**r)
        assert position not in found
        found.add(position)
        a = by_position[position]
        assert int(a["record_line"]) == line and a["case_sha"] == r["case_sha"]
        assert r["study"] == "e10" and not r["reused"] and a["action"] == r["action"]
        path = BASE / position / "calls" / f"00-{stage}.json"
        b = path.read_bytes()
        receipts[position] = sha256(b).hexdigest()
        rec = json.loads(b)
        assert rec["request"] == r["request"] and not rec["local_cache_hit"]
        assert rec["error"] is None and rec["stage"] == stage
        obj = rec["value"]
        d = obj if role == "H" else obj["diagnosis"]
        assert digest(obj) == a["raw_sha"] and digest(d) == a["diagnosis_sha"]
        assert (
            a["raw_answer"] == (d["answer"] or "")
            and a["raw_decision"] == d["decision"]
        )
        assert a["raw_citations"] == "|".join(d["citations"])
        error = r["action"] == "ERROR"
        assert error == (r["error"] is not None) == (a["validation"] != "valid")
        assert r["diagnosis"] == (None if error else d)
        if not error:
            assert r["action"] == d["decision"]
        answered = d["decision"] == "ANSWER" and bool(d["answer"])
        assert all(
            a[k] in (("yes", "no") if answered else ("na",))
            for k in ["raw_correct", "raw_citations_support_value"]
        )
        correct = answered and a["raw_correct"] == "yes"
        supported = correct and a["raw_citations_support_value"] == "yes"
        gate = d["decision"] == "ANSWER" and any(
            q["status"] != "SUPPORTED" for q in obj.get("requirements", [])
        )
        assert gate == (a["validation"] == "open required checklist item")
        assert not gate or (role == "S" and error)
        key = r["model"], r["arm"], r["family"], r["rep"]
        ident = dict(
            model=r["model"],
            arm=r["arm"],
            family=r["family"],
            rep=r["rep"],
            case_sha=r["case_sha"],
            server=rec["server_model"],
            fingerprint=rec["fingerprint"],
            reference=a["reference"],
            required_ids=a["required_ids"],
        )
        row = pairs.setdefault(key, dict(ident))
        assert all(row[k] == v for k, v in ident.items()) and role + "_line" not in row
        fields = dict(
            line=line,
            raw_sha=a["raw_sha"],
            diagnosis_sha=a["diagnosis_sha"],
            action=r["action"],
            validation=a["validation"],
            raw_answered=int(answered),
            correct=int(correct),
            raw=int(supported),
            delivered=int(supported and r["action"] == "ANSWER"),
            blocked=int(gate and supported),
            reason=a["reason"],
        )
        row.update({role + "_" + k: v for k, v in fields.items()})
    assert found == {k for k in by_position if "/effective/" in k}
    assert len(found) == 144 and set(pairs) == set(
        product(["pro", "flash"], "AB", range(6), range(1, 4))
    )
    assert len({p["case_sha"] for p in pairs.values()}) == 6
    assert all(
        len({r["case_sha"] for r in pairs.values() if r["family"] == f}) == 1
        for f in range(6)
    )
    rows = [pairs[k] for k in sorted(pairs)]
    return rows, digest(receipts)


def counts(rows):
    def joint(metric):
        labels = ("neither", "S_only", "H_only", "both")
        c = Counter(labels[2 * r["H_" + metric] + r["S_" + metric]] for r in rows)
        return {k: c[k] for k in reversed(labels)}

    return dict(
        n=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in rows[0]
            if k.endswith(
                ("_correct", "_raw", "_delivered", "_blocked", "_raw_answered")
            )
        },
        raw_pairs=joint("raw"),
        delivered_pairs=joint("delivered"),
    )


def check(rows, receipt_index):
    wins = [r for r in rows if r["S_raw"] and not r["H_raw"]]
    result = counts(rows)
    assert all(
        r["H_delivered"] == r["H_raw"]
        and r["S_delivered"] + r["S_blocked"] == r["S_raw"]
        for r in rows
    )
    assert all(r["S_blocked"] for r in wins)
    assert len(wins) == 3 and {(r["model"], r["family"]) for r in wins} == {
        ("flash", 5)
    }
    assert result["raw_pairs"] == dict(both=53, H_only=9, S_only=3, neither=7)
    assert result["delivered_pairs"] == dict(both=19, H_only=43, S_only=0, neither=10)
    assert len({r["S_raw_sha"] for r in wins}) == 2
    assert (
        len(
            {
                r["S_raw_sha"]
                for r in rows
                if r["family"] == 5 and r["model"] == "flash" and r["arm"] == "B"
            }
        )
        == 1
    )
    return dict(
        scope="E10 effective only, retrospective linkage of existing unblinded labels. No new grades.",
        protocol=PROTOCOL,
        pins={str(k.relative_to(ROOT)): v for k, v in INPUTS.items()},
        receipt_index_sha256=receipt_index,
        overall=result,
        model_arm={
            m + a: counts([r for r in rows if (r["model"], r["arm"]) == (m, a)])
            for m, a in product(("pro", "flash"), "AB")
        },
        family={f: counts([r for r in rows if r["family"] == f]) for f in range(6)},
        without_kiln=counts([r for r in rows if r["family"] != 5]),
        raw_S_only=wins,
    )


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in [[], ["--csv"]]:
        raise SystemExit("Use Python with assertions enabled. Optional argument --csv")
    data, index = linked_pairs()
    summary = check(data, index)
    if sys.argv[1:]:
        w = csv.DictWriter(sys.stdout, fieldnames=sorted(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
