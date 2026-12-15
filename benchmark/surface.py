"""Source-independent helpers extracted from the original development builder."""
import hashlib
import itertools
import json
import math
import re
import unicodedata
from pathlib import Path

SEED = "nlp1011-preview-20261201-v1"
STOP = set(
    "a an and are as at be by can did do does for from how i in is it of on or that the their to was were what when which who with would".split()
)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def rows(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in items))


def opaque(*values):
    raw = json.dumps([SEED, *values], ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:18]


def split_keys(family):
    """Join equal visible questions and supporting Wiki pages across datasets."""

    def normalize(value):
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())

    keys = list(family["group_keys"])
    keys.append("question:" + normalize(family["question"]))
    if family["source"].startswith(("MuSiQue", "2WikiMultiHopQA")):
        for idx in family["support"]:
            title = family["units"][idx].split("\n", 1)[0]
            keys.append("wiki-page:" + normalize(title.replace("_", " ")))
    return list(dict.fromkeys(keys))


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower())) - STOP


def scores(q, opts, pos, visible_context):
    tokens = words(q)

    def phrase(text):
        return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "

    visible = phrase(q + "\n" + visible_context)
    features = {
        "overlap": [len(tokens & words(s)) for s in opts],
        "jaccard": [
            len(tokens & words(s)) / max(1, len(tokens | words(s))) for s in opts
        ],
        "least_overlap": [-len(tokens & words(s)) for s in opts],
        "least_jaccard": [
            -len(tokens & words(s)) / max(1, len(tokens | words(s))) for s in opts
        ],
        "shortest": [-len(s) for s in opts],
        "longest": [len(s) for s in opts],
        "title_match": [
            int("\n" in s and phrase(s.split("\n", 1)[0]) in visible) for s in opts
        ],
    }
    return {
        k: (1 / v.count(max(v)) if v[pos] == max(v) else 0) for k, v in features.items()
    }


def choose_negatives(f):
    units, positive = f["units"], f["pos"]
    possible = [
        i
        for i in f.get("eligible", range(len(units)))
        if i not in f["support"] and units[i] and units[i] != units[positive]
    ]
    possible = [
        i
        for i in possible
        if all(units[i] not in v for j, v in enumerate(units) if i != j)
    ]
    qwords = words(f["question"])
    # On development, bracket the target on length and overlap where the source permits.
    # Three highest lexical matches alone can make "always choose least overlap" succeed.
    lexical = [len(qwords & words(s)) for s in units]
    jaccard = [len(qwords & words(s)) / max(1, len(qwords | words(s))) for s in units]
    lens = [len(s) for s in units]

    def pool_rank(trio):
        tie_cost = 0
        for feature in (lexical, jaccard, lens):
            vals = [feature[i] for i in trio]
            val = feature[positive]
            tie_cost += int(val < min(vals) or val > max(vals))
        length_error = sum(abs(math.log(lens[i] / lens[positive])) for i in trio)
        return (tie_cost, length_error - 0.25 * sum(lexical[i] for i in trio), trio)

    distinct = list({units[i]: i for i in possible}.values())
    if len(distinct) < 3:
        raise ValueError("too few distinct distractors")
    neg = list(min(itertools.combinations(distinct, 3), key=pool_rank))
    neg.sort(key=lambda i: opaque("order", f["id"], i))
    return neg
