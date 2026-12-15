"""Descriptive span-retention diagnostics on the original verifier inputs only."""

import re

STOP = set(
    "a an the of and or to for with from by in on at was were is are be been which what who whom whose how when where did do does has have had that this it its s".split()
)


def terms(text, drop=True):
    return set(re.findall(r"[^\W_]+", text.casefold())) - (STOP if drop else set())


def rubric_groups(ref):
    # Only the static sufficient Test rubric. No reference is used by the ranking.
    if ref["expected_action"] != "ANSWER":
        return []
    groups = []
    for piece in ref["evidence_rubric"].split("; and "):
        ids = set(re.findall(r"\[(P\d+\.S\d+)\]", piece))
        if not ids:
            raise ValueError("unparsed rubric")
        groups.append(ids)
    if set.union(*groups) != set(ref["span_quotes"]):
        raise ValueError("rubric span mismatch")
    return groups


def retain(question, spans, cited, unit, drop):
    texts = {s["id"]: s["text"] for s in spans}
    if not cited <= texts.keys():
        raise ValueError("nonvisible citation")

    def para(s):
        return s.split(".")[0]

    forced = {para(s) for s in cited}
    words = terms(question, drop)
    buckets = {}
    for sid, text in texts.items():
        buckets.setdefault(sid if unit == "sentence" else para(sid), set()).update(
            terms(text, drop)
        )
    top = sorted(buckets, key=lambda key: -len(words & buckets[key]))[:5]
    keep = {s for s in texts if (s if unit == "sentence" else para(s)) in top}
    union = keep | {s for s in texts if para(s) in forced}
    return keep, union


def cases(rows, unit="sentence", drop=True):
    for row in rows:
        if row["arm"] != "main_with_gap" or row["attempt"]["repair_mode"] != "none":
            continue
        for stage in ("verify", "walker"):
            payloads = [
                c["reconstructed"]["payload"]
                for c in row["calls"]
                if c["stage"] == stage
            ]
            if not payloads:
                continue
            visible = row["input"]
            if any(
                p["sentences"] != visible["sentences"]
                or p["question"] != visible["question"]
                for p in payloads
            ):
                raise ValueError("visible mismatch")
            cited = set()
            for p in payloads:
                if stage == "verify":
                    cited.update(p["draft"]["citations"])
                else:
                    cited.update(link["span"] for link in p["path"]["links"])
            spans = visible["sentences"]
            keep, union = retain(visible["question"], spans, cited, unit, drop)
            groups = rubric_groups(row["judge"]["diagnosis"]["reference"])
            yield dict(
                stage=stage,
                case_id=row["case_id"],
                family=row["family"],
                variant=row["variant"],
                calls=len(payloads),
                sentences=len(spans),
                cited=sorted(cited),
                top=sorted(keep),
                missed=sorted(cited - keep),
                retained=sorted(union),
                still_missing=sorted(cited - union),
                rubric_hops=len(groups),
                missing_hops=[sorted(g) for g in groups if not g & union],
                lost_alternatives=[
                    sorted(g - union) for g in groups if g & union and g - union
                ],
            )


def summarize(rows):
    out = {}
    for unit, drop in [("sentence", True), ("sentence", False), ("paragraph", True)]:
        panel = list(cases(rows, unit, drop))
        summary = {}
        for stage in ("verify", "walker"):
            rs = [r for r in panel if r["stage"] == stage]
            n = sum(r["sentences"] for r in rs)
            kept = sum(len(r["retained"]) for r in rs)
            summary[stage] = dict(
                cases=len(rs),
                calls=sum(r["calls"] for r in rs),
                no_citations=sum(not r["cited"] for r in rs),
                miss_any=sum(bool(r["missed"]) for r in rs),
                miss_after_union=sum(bool(r["still_missing"]) for r in rs),
                sentences=n,
                retained=kept,
                micro_reduction=round(1 - kept / n, 5),
                mean_case_reduction=round(
                    1 - sum(len(r["retained"]) / r["sentences"] for r in rs) / len(rs),
                    5,
                ),
                sufficient=sum(bool(r["rubric_hops"]) for r in rs),
                lost_full_hop=sum(bool(r["missing_hops"]) for r in rs),
                lost_corroboration=sum(bool(r["lost_alternatives"]) for r in rs),
            )
        out[unit + ("_filtered" if drop else "_all_terms")] = summary
    return out
