"""Read-only, post hoc E13 audit. Prints JSON. No model, Test or semantic grading."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "structured_repair_dev"
KEY = "421fb2216b9eb834d90e6f7504d5963279f5c10a34870e2003ea5420e4145df5"
RUN = HERE.parents[1] / "runs/structured_repair_dev" / KEY / "e13"
PINS = {
    RUN
    / "records.jsonl": "d149724484ccaca41bf4ebd889aa737ff616532cfb617c4db681a47069413374",
    RUN
    / "reviews.jsonl": "ff44efcd283906231c6c1395626953b5156e659554610cc1fae32f1d3d972790",
    RUN
    / "summary.json": "59c45e854d02277fd1d4c277df43717cb319c4e952141111ad8a91f6ef1433af",
    OLD
    / "PROTOCOL.md": "4e12341c1affc9e21933ecc025ca86cc0e572492ac50e36398d2b8c9031255d0",
    OLD
    / "review_20261212/Dev_Blind_Review.zip": "c72ad86629923200d37b87597a4c160485b01cd57953ae582083209aa2de39c4",
    OLD
    / "review_20261212/owner_crosswalk.csv": "cbeaac01bd0422e59328d0fb9e9409f1daaa96e903ff2dba71ac32b898a65a3f",
}
# Independent transcription of the 6 positive chains in repair_panel.py, zero-based.
CHAINS = [
    ("Vela", 1),
    ("1998", 2),
    ("Pia", 3),
    ("14", 1),
    ("Meral", 3),
    ("Quill Lab", 1),
]
MODELS = ("pro", "flash")
ARMS = "APVG"
FLAGS = (
    "exact_answer",
    "equivalent_answer",
    "original_joint",
    "unit_only_joint",
    "union_only_joint",
    "both_joint",
    "bridge_omission",
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(obj):
    return sha256(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def lines(name):
    return list(map(json.loads, (RUN / name).read_bytes().splitlines()))


def verify_files():
    check((OLD / "protocol.sha256").read_text().strip() == KEY, "protocol")
    for p, h in PINS.items():
        check(sha256(p.read_bytes()).hexdigest() == h, p.name)


def match_unit(family, answer):
    # Deliberately limited to this one question and this exact expression.
    return family == 3 and answer.casefold().strip() == "14 liters per minute"


def mentioned(text, visible):
    return set(re.findall(r"(?<![\w.])P[1-9]\d*\.S[1-9]\d*(?!\w|\.\d)", text)) & set(
        visible
    )


def inspect(r, reviews):
    f = r["family"]
    expected, idx = CHAINS[f]
    bridge = f"P{idx}.S1"
    added = "P4.S1"
    proof = {bridge, added}
    d = r["diagnosis"]
    if d is not None:
        j = reviews[r["review_id"]]
        check(
            digest([j["visible"], d]) == r["review_id"]
            and j["candidate"] == d
            and j["answers"] == [expected]
            and set(j["reference_path"]) == proof
            and j["expected"] == "ANSWER"
            and d["decision"] == r["action"],
            "review linkage",
        )
        visible = {x["id"] for x in j["visible"]["sentences"]}
        check(proof <= visible and set(d["citations"]) <= visible, "bad ref")
        if f == 3:
            check("liters per minute" in j["visible"]["question"], "unit not specified")
    else:
        check(r["action"] == "ERROR" and not r.get("review_id"), "error state")
        visible = set()
        d = {}
    answer = d.get("answer") or ""
    exact = answer.casefold().strip() == expected.casefold()
    equiv = exact or match_unit(f, answer)
    ids = set(d.get("citations", []))
    expl = mentioned(d.get("explanation", ""), visible)
    check(
        r["effective_alias_citation_proxy"] == (exact and proof <= ids),
        "original proxy drift",
    )
    return dict(
        model=r["model"],
        arm=r["arm"],
        family=f,
        rep=r["rep"],
        action=r["action"],
        request=r["request"],
        review_id=r.get("review_id"),
        reused=r["reused"],
        bridge=bridge,
        added=added,
        formal=sorted(ids),
        mentions=sorted(expl),
        extra_from_union=sorted(expl - ids - proof),
        answer=answer,
        exact_answer=exact,
        equivalent_answer=equiv,
        original_joint=exact and proof <= ids,
        unit_only_joint=equiv and proof <= ids,
        union_only_joint=exact and proof <= ids | expl,
        both_joint=equiv and proof <= ids | expl,
        bridge_omission=equiv and bridge not in ids and added in ids and bridge in expl,
    )


def counts(items):
    return {k: sum(x[k] for x in items) for k in FLAGS}


def audit():
    verify_files()
    all_rows = lines("records.jsonl")
    jobs = lines("reviews.jsonl")
    reviews = {r["review_id"]: r for r in jobs}
    check(len(all_rows) == 324 and len(reviews) == len(jobs) == 237, "E13 input")
    src = [
        r for r in all_rows if r["stage"] == "answerer" and r["variant"] == "effective"
    ]
    table = {
        (r["model"], r["arm"], r["family"], r["rep"]): inspect(r, reviews) for r in src
    }
    check(
        len(src) == 144
        and set(table) == set(product(MODELS, ARMS, range(6), range(1, 4))),
        "positions",
    )
    rows = [table[k] for k in sorted(table)]
    for r in rows:
        arm = "V" if r["reused"] else r["arm"]
        if r["reused"]:
            check(
                r["arm"] == "G"
                and table[r["model"], "V", r["family"], r["rep"]]["review_id"]
                == r["review_id"],
                "invalid reuse",
            )
        receipt = (
            RUN
            / r["model"]
            / f"round-{r['rep']}"
            / str(r["family"])
            / "answerer"
            / "effective"
            / arm
            / "calls"
            / "00-answerer.json"
        )
        raw = json.loads(receipt.read_bytes())
        check(raw["request"] == r["request"], "receipt key")
        if r["review_id"]:
            check(raw["value"] == reviews[r["review_id"]]["candidate"], "receipt value")
    omissions = [x for x in rows if x["equivalent_answer"] and not x["unit_only_joint"]]
    check(
        all(x["bridge_omission"] and x["formal"] == [x["added"]] for x in omissions),
        "different omission pattern",
    )
    units = [x for x in rows if x["equivalent_answer"] and not x["exact_answer"]]
    contrasts = {}
    for model in MODELS:
        for left, right in ("AV", "VG", "AP"):
            pairs = [
                (table[model, left, i, r], table[model, right, i, r])
                for i, r in product(range(6), range(1, 4))
            ]

            def flips(k):
                return {
                    sign: [
                        [x["family"], x["rep"]]
                        for x, y in pairs
                        if int(y[k]) - int(x[k]) == d
                    ]
                    for sign, d in (("gain", 1), ("loss", -1))
                }

            contrasts[f"{model}/{right}-{left}"] = {k: flips(k) for k in FLAGS}
    losses = contrasts["pro/V-A"]["original_joint"]["loss"]
    for i, r in losses:
        a, v = table["pro", "A", i, r], table["pro", "V", i, r]
        check(
            a["answer"] == v["answer"]
            and v["bridge_omission"]
            and set(a["formal"]) - set(v["formal"]) == {v["bridge"]},
            "Pro paired loss",
        )
    return dict(
        scope="Dev E13 effective positions only. Post hoc proxies, not semantic grades or method effects.",
        protocol=KEY,
        source_pins={str(p.relative_to(HERE.parents[1])): h for p, h in PINS.items()},
        positions=len(rows),
        physical_receipts=sum(not r["reused"] for r in rows),
        actions=Counter(x["action"] for x in rows),
        total=counts(rows),
        by_arm={
            m + "/" + a: counts([x for x in rows if (x["model"], x["arm"]) == (m, a)])
            for m, a in product(MODELS, ARMS)
        },
        unit_only_family=Counter(x["family"] for x in units),
        unit_rescued=sum(x["unit_only_joint"] for x in units),
        omissions_by_family=Counter(x["family"] for x in omissions),
        omissions_unique_review_ids=len({x["review_id"] for x in omissions}),
        omissions_unique_candidates=len(
            {digest(reviews[x["review_id"]]["candidate"]) for x in omissions}
        ),
        omissions_reused=sum(x["reused"] for x in omissions),
        extra_from_union_positions=sum(bool(x["extra_from_union"]) for x in rows),
        paired=contrasts,
        positions_audit=rows,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
