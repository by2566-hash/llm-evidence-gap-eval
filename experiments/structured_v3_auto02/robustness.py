"""Pre-semantic action checks; no outcomes inferred from failed calls. Safe primary bounds."""

from intake import J, v, rows, once, blob, read, sha, m, I
from collections import Counter, defaultdict


def run():
    root = v.e11root()
    out = J / "e11"
    manifest = read(root / "manifest.json")
    results = [read(root / f"slots/{i:04}/result.json") for i in range(576)]
    log = read(root / "summary.json")
    assert (
        log["logical"] == len(results) == 576 and m.digest(results) == log["rows_sha"]
    )
    assert sum(r["physical"] for r in results) == log["physical"]
    assert sum(r["held_nano"] + r["cost_nano"] for r in results) == round(
        log["exposure_usd"] * 1e9
    )
    aliases = read(root / "owner_map.json")
    views = [
        v.read(x.encode()) for x in (root / "phase1.jsonl").read_text().splitlines()
    ]
    assert set(aliases) - {None} == {q["alias"] for q in views}
    report = dict(
        cost=log,
        nonempty=sum(bool(a) for a in aliases),
        aliases=len(views),
        views=len(
            set(m.digest({k: v for k, v in r.items() if k != "alias"}) for r in views)
        ),
    )
    for model in ("pro", "flash"):
        by = defaultdict(dict)
        for i, r in enumerate(results):
            if r["model"] != model:
                continue
            by[r["family"], r["variant"], r["rep"]][r["arm"]] = r
        assert len(by) == 144 and all(set(p) == {"A", "B"} for p in by.values())
        suff = {"applicable", "equivalent"}

        def measure(skip=None):
            sub = [(f, v, p["A"], p["B"]) for (f, v, _), p in by.items() if f != skip]
            opportunity = Counter(
                f for f, v, a, b in sub if v == "distractor" and a["action"] == "ANSWER"
            )
            data = dict(
                max_possible_positive_families=len(opportunity),
                baseline_distractor_answers_by_family=opportunity,
            )
            for arm in "AB":
                rs = [(f, v, a if arm == "A" else b) for f, v, a, b in sub]
                data[arm] = dict(
                    overrefusal=sum(
                        v in suff and r["action"] == "ABSTAIN" for f, v, r in rs
                    ),
                    distractor_answer=sum(
                        v == "distractor" and r["action"] == "ANSWER" for f, v, r in rs
                    ),
                    error=sum(r["action"] == "ERROR" for _, _, r in rs),
                    tokens=sum(r["tokens"] for _, _, r in rs),
                )
            data["error_new"] = [
                b["ordinal"]
                for f, v, a, b in sub
                if a["action"] != "ERROR" and b["action"] == "ERROR"
            ]
            data["error_resolved"] = [
                a["ordinal"]
                for f, v, a, b in sub
                if a["action"] == "ERROR" and b["action"] != "ERROR"
            ]
            return data

        report[model] = dict(
            all=measure(),
            omit_flagged_time_family=measure(8),
            leave_one={str(f): measure(f) for f in range(12)},
        )
        print(model, report[model]["all"])
    once(out / "action_checks.json", blob(report))
    once(
        out / "run_index.json",
        blob(
            dict(
                files=read(v.N / "records/e11_completed.json")["files"],
                slot_hashes=[
                    dict(
                        ordinal=x["ordinal"],
                        receipt=x["receipt"],
                        request=x["request"],
                        result=sha(root / f"slots/{x['ordinal']:04}/result.json"),
                    )
                    for x in results
                ],
            )
        ),
    )
    panel = read(I / "R_public_01_plan.json")
    assert len(panel["items"]) == 32 and len(panel["slots"]) == 384
    assert m.digest(panel) == read(I / "verified.json")["R"]["plan_sha256"]
    decisions = rows(J / "overlap/final.csv")
    once(
        J / "overlap/check.json",
        blob(
            dict(
                plan=m.digest(panel),
                initial=Counter(r["decision"] for r in rows(J / "public01/final.csv")),
                pairs={r["key"]: r["overlap_assessment"] for r in decisions},
                all_independent=all(
                    r["overlap_assessment"] == "independent" for r in decisions
                ),
            )
        ),
    )


if __name__ == "__main__":
    run()
