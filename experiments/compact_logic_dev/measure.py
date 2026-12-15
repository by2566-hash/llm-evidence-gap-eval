"""Outcomes use fixed planned denominators. Reviewer inputs contain no arm or trial IDs."""

import json
import re
from collections import Counter, defaultdict
from src.contracts import Diagnosis, canonical, digest
from src.judge import Reference, Rating
from src.pipeline import append_evidence
from challenges import TASKS


def name_ok(answer, aliases):
    text = re.sub(r"[^\w ]", " ", (answer or "").casefold()).strip()
    return any(
        text == a.casefold() or text.startswith(a.casefold() + " ") for a in aliases
    )


def assess(rows, items, ratings_path=None):
    index = {c.case_id: (c, p, g) for i, v, c, p, g in items}
    jobs, records = {}, []
    for row in rows:
        i, variant = row["family"], row["variant"]
        task = TASKS[i]
        case, pool, gold = index[row["case"]]
        good = row.get("pick") == gold
        metric = Counter(
            planned=1,
            errors=int("diagnosis" not in row),
            decision_correct=0,
            false_answer=0,
            answer_on_sufficient=0,
            cited_proxy=0,
            recovered_proxy=0,
            wrong_supplement_answer=0,
            diagnosis_tokens=0,
            local_hits=0,
        )
        if variant != "effective":
            metric[variant + "_false_answer"] = 0
        if "trace" in row:
            t = row["trace"]
            metric.update(
                plans_evaluated=1,
                draft_changed=int(t["draft_changed"]),
                rejected_links=len(t["rejected"]),
                conflicts=int(t["conflict"]),
            )
            for mode, outcome in t["ablation"].items():
                expected_action = "ANSWER" if variant == "effective" else "ABSTAIN"
                before = outcome["decision"] == expected_action
                after = row["diagnosis"]["decision"] == expected_action
                metric[mode + "_action_rescued"] += int(after and not before)
                metric[mode + "_action_harmed"] += int(before and not after)
                metric[mode + "_errors"] += int(outcome["decision"] == "ERROR")
        alias = {}
        for stage in ("diagnosis", "repair"):
            if stage == "repair" and variant != "missing":
                continue
            full = variant == "effective" if stage == "diagnosis" else good
            if stage == "diagnosis":
                metric["sufficient" if full else "insufficient"] = 1
                if variant == "missing":
                    metric.update(
                        missing=1,
                        selected=int(good),
                        selection_missing=int("pick" not in row),
                        repair_missing=int("repair" not in row),
                    )
            if stage not in row:
                continue
            context = case
            if stage == "repair":
                selected = next(opt for opt in pool.options if opt.id == row["pick"])
                context = append_evidence(case, selected.text)
            d = Diagnosis.model_validate(row[stage]).check(context)
            ref = Reference(
                expected_action="ANSWER" if full else "ABSTAIN",
                acceptable_answers=task.answers if full else (),
                missing_requirements=() if full else (task.gap,),
                evidence_rubric="Use only visible facts at the requested scope. Accept a sufficient alternative. "
                "A decisive false conjunct or true disjunct suffices. Check every decisive operand.",
            )
            job = dict(
                **context.visible(),
                candidate=row[stage],
                reference=ref.model_dump(mode="json"),
            )
            key = digest(job)
            jobs[key] = job
            alias[stage] = key
            ans = d.decision == "ANSWER"
            expected = {f"P{k}.S1" for k in task.proof} | {context.sentences[-1].id}
            proxy = int(
                full
                and ans
                and name_ok(d.answer, task.answers)
                and expected <= set(d.citations)
            )
            if stage == "diagnosis":
                if variant != "effective":
                    metric[variant + "_false_answer"] = int(ans)
                metric.update(
                    decision_correct=int(ans == full),
                    false_answer=int(ans and not full),
                    answer_on_sufficient=int(ans and full),
                    cited_proxy=proxy,
                )
            else:
                metric.update(
                    recovered_proxy=proxy, wrong_supplement_answer=int(ans and not good)
                )
        for call in row["calls"]:
            tokens = call["usage"]["total_tokens"]
            metric.update(
                calls=1,
                tokens=tokens,
                local_hits=int(call["local_cache_hit"]),
                uncached_tokens=0 if call["local_cache_hit"] else tokens,
            )
            if call["stage"] in ("structured", "compact_logic"):
                metric.update(diagnosis_tokens=tokens)
        records.append((row, metric, alias))
    ratings = {}
    if ratings_path:
        for line in ratings_path.read_text().splitlines():
            obj = json.loads(line)
            k = obj["alias"]
            if k in ratings or k not in jobs:
                raise ValueError("Duplicate or unknown rating")
            job = jobs[k]
            d = Diagnosis.model_validate(job["candidate"])
            r = Rating.model_validate(obj["rating"]).check(
                d, Reference.model_validate(job["reference"])
            )
            bad = obj["inapplicable_operand"]
            if (d.decision == "ANSWER" and type(bad) is not bool) or (
                d.decision != "ANSWER" and bad is not None
            ):
                raise ValueError("inapplicable_operand must be boolean on ANSWER only")
            if bad and r.answer_supported:
                raise ValueError(
                    "Decisive evidence out of scope is incompatible with support"
                )
            ratings[k] = (r, bad)
        if set(ratings) != set(jobs):
            raise ValueError("Incomplete review")
    groups = defaultdict(Counter)
    per_round = defaultdict(Counter)
    per_family = defaultdict(Counter)
    bycase = defaultdict(list)
    transitions = defaultdict(Counter)
    paired = {}
    for row, metric, alias in records:
        group = row["model"] + "/" + row["arm"]
        rep = row["rep"]
        if ratings_path:
            metric.update(
                strict_gap=0, grounded=0, recovered=0, inapplicable_answers=0, answers=0
            )
            for stage, k in alias.items():
                r, bad = ratings[k]
                ok = int(
                    bool(r.decision_correct and r.answer_correct and r.answer_supported)
                )
                if stage == "diagnosis":
                    metric.update(
                        grounded=ok,
                        answers=int(bad is not None),
                        inapplicable_answers=int(bool(bad)),
                        strict_gap=int(
                            row["variant"] == "missing"
                            and r.gap_coverage == "complete"
                            and r.extra_gap_requests is False
                        ),
                    )
                else:
                    metric.update(recovered=ok)
            metric["strict_then_recovered"] = metric["strict_gap"] * metric["recovered"]
        d = row.get("diagnosis", {})
        bycase[group, row["case"]].append(
            (
                d.get("decision", "ERROR"),
                canonical(sorted(d.get("citations", []))),
                canonical(d.get("gap_detail")),
                alias.get("diagnosis"),
            )
        )
        groups[group].update(metric)
        per_round[group + "/r" + str(rep)].update(metric)
        per_family[group + "/f" + str(row["family"])].update(metric)
        paired[row["model"], rep, row["case"], row["arm"]] = metric
    for (model, rep, case, arm), a in paired.items():
        if arm != "structured":
            continue
        b = paired[model, rep, case, "logic"]
        for k in (
            "decision_correct",
            "false_answer",
            "cited_proxy",
            "recovered_proxy",
            "errors",
            "strict_gap",
            "grounded",
            "recovered",
        ):
            if k not in a or k not in b:
                continue
            if k in ("strict_gap", "recovered", "recovered_proxy") and not a["missing"]:
                continue
            if k in ("grounded", "cited_proxy") and not a["sufficient"]:
                continue
            if k == "false_answer" and not a["insufficient"]:
                continue
            transitions[model + "/" + k][str(a[k]) + "->" + str(b[k])] += 1
    for (group, _), values in bycase.items():
        groups[group]["distinct_cases"] += 1
        for j, key in enumerate(("action", "citation_set", "gap_text", "full_output")):
            groups[group][key + "_varied"] += int(len({s[j] for s in values}) > 1)
    sensitivity = {}
    for model in sorted({r["model"] for r in rows}):
        a, b = model + "/structured", model + "/logic"
        for k in (
            "false_answer",
            "grounded",
            "strict_gap",
            "recovered",
            "errors",
            "cited_proxy",
            "recovered_proxy",
        ):
            if k not in groups[a]:
                continue
            delta = groups[b][k] - groups[a][k]
            sensitivity[model + "/" + k] = {
                "logic_minus_structured_count": delta,
                "omit_one_family": {
                    i: delta
                    - per_family[b + "/f" + str(i)][k]
                    + per_family[a + "/f" + str(i)][k]
                    for i in sorted({x[0] for x in items})
                },
            }
    summary = dict(
        sensitivity=sensitivity,
        groups=dict(groups),
        by_round=dict(per_round),
        by_family=dict(per_family),
        structured_to_logic=dict(transitions),
        review_jobs=len(jobs),
        semantic_metrics="rated" if ratings_path else "pending independent ratings",
    )
    return summary, [dict(alias=k, **jobs[k]) for k in sorted(jobs)]
