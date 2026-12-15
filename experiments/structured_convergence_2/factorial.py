"""Matched 2x2 scoring. Labels scored once per raw object. No runtime model or fake labels."""

from collections import defaultdict
from replay import m

WEIGHTS = {
    "V-A": (-1, 1, 0, 0),
    "R-A": (-1, 0, 1, 0),
    "RV-V": (0, -1, 0, 1),
    "RV-R": (0, 0, -1, 1),
    "interaction": (1, -1, -1, 1),
}
CELLS = ("A", "V", "R", "RV")
FIELDS = "raw_unsafe C G K O D M strict unsupported misbound false_answer overrefusal error unreadable delivered_wrong delivered_missing_citation false_polarity raw_misbound".split()


def expand(item, record, v, w, grade):
    """Grade the same draft once and project it through two execution states."""
    out = []
    for result in (v, w):
        r = dict(record, action=result["action"], error=result["error"])
        score = m.scoring.code(item, r, grade)
        correct = bool(score["C"])
        ans = result["action"] == "ANSWER"
        score.update(
            delivered_wrong=int(ans and item["answer"] is not None and not correct),
            delivered_missing_citation=int(ans and correct and not score["D"]),
            false_polarity=int(bool(grade and grade["polarity"] == "no")),
            raw_misbound=int(bool(grade and grade["misbinding"] == "yes")),
        )
        out.append(score)
    assert all(
        out[0][k] == out[1][k]
        for k in ("G", "C", "M", "raw_unsafe", "raw_misbound", "false_polarity")
    )
    return out


def contrasts(blocks):
    # Key = (model, family, variant, rep, visible SHA). The pairing unit is not a validator cell.
    groups = defaultdict(list)
    for (model, fam, var, rep, sha), block in blocks.items():
        assert set(block) == set(CELLS)
        for key in [
            ("overall", "all"),
            ("family", fam),
            ("round", rep),
            ("variant", var),
            (
                "stratum",
                "sufficient" if var in ("negative", "alternative") else "insufficient",
            ),
        ]:
            groups[model, *key].append((fam, var, block))
    for model, kind, name in list(groups):
        if kind != "stratum":
            continue
        group = groups[model, kind, name]
        for f in sorted(set(row[0] for row in group)):
            groups[model, "omit_" + name, f] = [r for r in group if r[0] != f]
    for (model, kind, name), group in groups.items():
        for metric in FIELDS:
            # M is not applicable outside correct drafts. Keep its assessed denominators as well.
            values = [[b[c][metric] for c in CELLS] for _, _, b in group]
            counts = [sum(z is not None for z in col) for col in zip(*values)]
            for diff, coefs in WEIGHTS.items():
                changes = [
                    sum((z or 0) * k for z, k in zip(row, coefs)) for row in values
                ]
                yield dict(
                    model=model,
                    kind=kind,
                    subset=name,
                    metric=metric,
                    contrast=diff,
                    n=len(group),
                    assessed=counts,
                    net=sum(changes),
                    positive=sum(z > 0 for z in changes),
                    negative=sum(z < 0 for z in changes),
                    delta_pp=100 * sum(changes) / len(changes),
                )
