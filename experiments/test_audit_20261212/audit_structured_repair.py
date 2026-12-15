"""Offline post hoc audit of Structured. Rebuild all 12 paths before comparing to the earlier table."""

import asyncio
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import sys
from zipfile import ZipFile
from pydantic import ValidationError

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parents[1] / "scripts"),
    str(HERE.parent / "structured_repair_dev"),
]
from audit_luna_results import MAIN, ORACLE, O, read, require, score, verify  # noqa: E402
from audit_oracle import BlindCase, Pool, Replay, CFG, Model, Runner, append_evidence  # noqa: E402


async def rebuild(z, grades, mats, mapping):
    def lines(name):
        return [json.loads(line) for line in z.read(name).splitlines()]

    def jobs(arm, mode):
        selected = [
            r
            for p in z.namelist()
            if p.startswith(f"runs/frozen_test_v4pro/arms/{arm}/attempts/")
            and p.endswith(".json")
            for r in (json.loads(z.read(p)),)
            if r["method"] == "structured" and r["repair_mode"] == mode
        ]
        result = {r["case_id"]: r for r in selected}
        require(len(result) == len(selected) == 12, "task coverage")
        return result

    main = jobs(MAIN, "selector")
    oracle = jobs(ORACLE, "oracle")
    families = sorted(
        json.loads(z.read("step2/preview_test/owner/key.json")), key=lambda f: f["qid"]
    )
    cases = {
        r["case_id"]: BlindCase.model_validate(r)
        for r in lines("step2/preview_test/blind/cases.jsonl")
    }
    pools = {
        r["case_id"]: Pool.model_validate(r)
        for r in lines("step2/preview_test/postseal/pools.jsonl")
    }
    gold = dict(
        line.split("\t")
        for line in z.read("private/test_review_20261208/oracle.tsv")
        .decode()
        .splitlines()
    )
    base = f"runs/frozen_test_v4pro/arms/{MAIN}/"
    raw = z.read(base + "cache.db")
    require(
        not any(n.startswith(base + "cache.db-") for n in z.namelist()), "unmerged WAL"
    )
    results = []
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.deserialize(raw[:18] + b"\x01\x01" + raw[20:])
        conn.execute("PRAGMA query_only=ON")
        require(
            conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
            "cache integrity",
        )
        db = Replay(conn)
        for i, f in enumerate(families, 1):
            cid = f["case_ids"]["incomplete"]
            r = main[cid]
            run = r["run_id"]
            case = cases[cid]
            diagnosis = db.open_seal(run, case).model_dump(mode="json")
            dk = score.digest([run, cid, "diagnosis", None, diagnosis])
            g = grades[dk]
            require(
                f["positive"] == gold[cid] and mats[dk][2].expected_action == "ABSTAIN",
                "reference",
            )
            if diagnosis["decision"] == "ANSWER":
                group = "unsupported_answer"
            else:
                require(
                    g["decision_correct"]
                    and g["gap_coverage"] == "complete"
                    and type(g["extra_gap_requests"]) is bool,
                    "gap scoring",
                )
                group = "complete_extra" if g["extra_gap_requests"] else "pass"
            model = Model(
                db, CFG, transport=object()
            )  # Replay.cached raises on any miss.
            runner = Runner(model)
            sk, pick = await runner.select(run, case, lambda: pools[cid], with_gap=True)
            require(sk == r["selection_key"] and pick == r["selection"], "selection")
            hit = pick == gold[cid]
            aug = append_evidence(case, db.read("stage5_repair", sk)["data"]["text"])
            try:
                output = (await runner.answer_selected(case, sk)).model_dump(
                    mode="json"
                )
            except ValidationError as exc:
                require(
                    not hit
                    and r["stages"]["repair"]["status"] == "ERROR"
                    and str(exc) == r["stages"]["repair"]["error"],
                    "unexpected failure",
                )
                output = None
            calls = [c for c in r["calls"] if c["stage"] in ("selector", "answerer")]
            require(
                [(c["stage"], c["key"]) for c in model.calls]
                == [(c["stage"], c["key"]) for c in calls],
                "replay",
            )
            require(output == r.get("repair"), "repair mismatch")
            row = dict(
                family=i,
                case_id=cid,
                diagnosis=group,
                diagnosis_key=dk,
                hit=hit,
                repair_status=r["stages"]["repair"]["status"],
                answerer_key=calls[-1]["key"],
                cached=calls[-1]["cached"],
                recovered=False,
            )
            results.append(row)
            if output is None:
                row.update(outcome="execution_error")
                continue
            k = score.digest([run, cid, "repair", pick, output])
            c, v, ref = mats[k]
            require(
                aug == c
                and v.model_dump(mode="json") == output
                and hit
                and ref.expected_action == "ANSWER",
                "grading inputs",
            )
            a = grades[k]
            other = oracle[cid]
            oc = [call for call in other["calls"] if call["stage"] == "answerer"]
            same = (
                len(oc) == 1
                and oc[0]["key"] == row["answerer_key"]
                and oc[0]["cached"]
                and other["repair"] == output
                and score.digest(
                    [
                        other["run_id"],
                        cid,
                        "repair",
                        other["oracle_option_id"],
                        other["repair"],
                    ]
                )
                == k
            )
            require(same, "oracle mismatch")
            ids = set(v.citations)
            appended = {x.id for x in aug.sentences[len(case.sentences) :]}
            mentions = set(re.findall(r"P[0-9]+[.]S[0-9]+", v.explanation))
            if v.decision == "ABSTAIN":
                require(
                    mapping[k] is None
                    and a["answer_correct"] is None
                    and not a["decision_correct"],
                    "rule only",
                )
                outcome = "abstained"
            else:
                require(mapping[k] and a["decision_correct"], "semantic")
                if not a["answer_correct"]:
                    outcome = "wrong_answer"
                elif not a["answer_supported"]:
                    outcome = "correct_unsupported"
                else:
                    outcome = "supported"
            row.update(
                outcome=outcome,
                recovered=outcome == "supported",
                repair_key=k,
                semantic_request=mapping[k],
                same_cached_oracle_and_grade_key=same,
                submitted_answer=v.answer,
                exact_accepted_alias=(
                    v.answer in ref.acceptable_answers
                    if v.decision == "ANSWER"
                    else None
                ),
                citations=sorted(ids),
                appended_ids=sorted(appended),
                explicit_ids_in_explanation=sorted(mentions),
                reference_span_ids=sorted(ref.span_quotes),
            )
    return results


def audit():
    grades, _, sha, issues = verify()
    require(
        sha == read(HERE / "audit.json")["archive_sha256"], "frozen grading archive"
    )
    _, mats, mapping, _, _ = score.preflight()
    with ZipFile(score.TRACK2) as z:
        rows = asyncio.run(rebuild(z, grades, mats, mapping))
    old = read(HERE / "structured_posthoc.json")["selection_on_original_incomplete"]
    require(
        len(rows) == len(old) == 12
        and all(all(a[k] == v for k, v in b.items()) for a, b in zip(rows, old)),
        "posthoc comparison",
    )
    strict = [r for r in rows if r["diagnosis"] == "pass"]
    lost = [r for r in strict if not r["recovered"]]
    require(
        all(r["hit"] for r in strict) and len(strict) == 10 and len(lost) == 6,
        "conditional paths",
    )
    require(all(r["cached"] for r in lost), "cache coverage")
    require(
        not any(r.get("repair_key") in e["logical_keys"] for r in lost for e in issues),
        "grade flag",
    )
    require(
        all(
            r.get("exact_accepted_alias") for r in strict if r["outcome"] != "abstained"
        ),
        "answer field check",
    )
    for r in lost:
        i = r["family"]
        if r["outcome"] == "correct_unsupported":
            missing = {2: {"P17.S1"}, 8: {"P1.S2", "P2.S5"}, 11: {"P1.S5"}}[i]
            require(
                missing <= set(r["reference_span_ids"])
                and not missing.intersection(r["citations"]),
                "missing citation",
            )
            r.update(
                reviewed_missing_any_of=sorted(missing),
                missing_mentioned_in_explanation=sorted(
                    missing.intersection(r["explicit_ids_in_explanation"])
                ),
            )
    require(
        sum(r["recovered"] for r in rows)
        == read(O / "summary.json")["table1_main"]["arms"]["structured"]["metrics"][
            "supported_recovery_selector"
        ]["numerator_confirmed"],
        "official",
    )
    return dict(
        scope="Post hoc Structured only. Frozen labels, targeted non-blind review. Replays do not count as generations.",
        archive_sha256=sha,
        strict_outcomes=Counter(r["outcome"] for r in strict),
        strict_answerer_cache_hits=sum(r["cached"] for r in strict),
        strict_losses=[r["family"] for r in lost],
        effective=sum(r["hit"] for r in rows),
        all_supported=sum(r["recovered"] for r in rows),
        paths=rows,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
