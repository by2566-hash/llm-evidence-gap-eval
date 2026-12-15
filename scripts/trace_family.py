"""Join anonymous frozen ratings by family. No text, model calls or regrading."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replay"))
from reproduce import hit, load, rec, strict


def index(rows, **filters):
    selected = [row for row in rows if all(row[k] == v for k, v in filters.items())]
    result = {r["family"]: r for r in selected}
    if len(selected) != 12 or set(result) != set(range(1, 13)):
        raise ValueError(f"Expected one row per family: {filters}")
    return result


def outcome(r):
    if r["status"] != "VALID":
        return r["status"]
    if not hit(r):
        return "wrong selection"
    if r["action"] == "ABSTAIN":
        return "abstained"
    if not r["correct"]:
        return "incorrect"
    if not r["support"]:
        return "citation shortfall"
    if not rec(r):
        raise ValueError("Unexpected action")
    return "recovered"


def traces():
    base = ROOT / "replay"
    for line in (base / "SHA256SUMS").read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        if hashlib.sha256((base / path).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Integrity error: {path}")
    diag, repair = load("diagnosis", 240), load("repair", 132)
    reader = index(load("reader", 47), condition="incomplete")
    methods = ("structured", "combined")
    initial = {m: index(diag, method=m, condition="incomplete") for m in methods}
    main = {m: index(repair, method=m, arm="main_with_gap") for m in methods}
    omitted = index(repair, method="combined", arm="selector_without_gap")
    oracle = index(repair, method="combined", arm="oracle_recovery")
    rows = []
    for i in range(1, 13):
        row = {"family": i, "reader_strict": strict(reader[i]),
               "report_changed": bool(reader[i]["report_changed"]),
               "without_report": outcome(omitted[i]), "oracle": outcome(oracle[i])}
        for m in methods:
            r = main[m][i]
            row[m] = {"strict": strict(initial[m][i]), "selected": hit(r),
                      "outcome": outcome(r), "cached": bool(r["reuse"]) if r["answerer"] else None}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", type=int, choices=range(1, 13))
    args = parser.parse_args()
    rows = traces()
    if args.family:
        print(json.dumps(rows[args.family - 1], indent=2))
        return
    print("Original incomplete condition. * marks a strict gap diagnosis.")
    print("ID   Structured             Combined               No report            Oracle")
    for row in rows:
        def fmt(m):
            return ("*" if row[m]["strict"] else " ") + row[m]["outcome"]
        print(f"{row['family']:02}  {fmt('structured'):23}{fmt('combined'):23}"
              f" {row['without_report']:21}{row['oracle']}")
    subset = [r["structured"] for r in rows if r["structured"]["strict"]]
    print(f"Structured strict: {len(subset)}, selected: {sum(r['selected'] for r in subset)}")
    print(dict(Counter(r["outcome"] for r in subset)))


if __name__ == "__main__":
    main()
