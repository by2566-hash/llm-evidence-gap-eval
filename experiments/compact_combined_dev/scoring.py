"""Outcome scoring is separate from the inference boundary."""
from collections import Counter, defaultdict
import json
import random
import re
from statistics import mean

from panel import FAMILIES
from src.contracts import Diagnosis, digest
from src.pipeline import append_evidence
from src.judge import Rating, Reference

ARMS = ("structured", "combined", "compact")


def norm(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def matches(item, diagnosis, proof=None):
    if not diagnosis or diagnosis["decision"] != "ANSWER":
        return False
    f = FAMILIES[item.family]
    return (norm(diagnosis["answer"]) in {norm(a) for a in f.answers}
            and any(group <= set(diagnosis["citations"]) for group in
                    (item.proofs if proof is None else proof)))


def paired_interval(diffs):
    rng = random.Random(1011)
    draws = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(4000))
    return {"mean_delta": mean(diffs), "descriptive_95pct": [draws[99], draws[3899]]}


def aggregate(items, rows):
    arms = {}
    family = defaultdict(lambda: defaultdict(Counter))
    for arm in ARMS:
        counter = Counter()
        routes = Counter()
        token_totals = []
        for it in items:
            row = rows[arm, it.case.case_id]
            gold = "ANSWER" if it.proofs else "ABSTAIN"
            d = row.get("diagnosis")
            hit = bool(d and d["decision"] == gold)
            a = family[arm][it.family]
            a["decisions"] += hit
            counter["decision_correct"] += hit
            counter["false_answer"] += bool(d and not it.proofs and d["decision"] == "ANSWER")
            counter["diagnosis_errors"] += d is None
            counter["answer_correct_with_required_citations"] += matches(it, d)
            a["grounded_proxy"] += matches(it, d)
            if arm == "compact":
                routes.update(row["trace"].get("routes", []))
                draft = row["trace"].get("reader", {}).get("diagnosis")
                counter["draft_only_decision_correct"] += bool(draft and draft["decision"] == gold)
                counter["draft_only_grounded_proxy"] += matches(it, draft)
            for stage, u in row["usage"].items():
                for field in ("requests", "prompt_tokens", "completion_tokens"):
                    counter[stage + "_" + field] += u[field]
                a["tokens"] += u["prompt_tokens"] + u["completion_tokens"]
            u = row["usage"]["diagnosis"]
            token_totals.append(u["prompt_tokens"] + u["completion_tokens"])
            if it.condition == "incomplete":
                selected = row.get("selection") == it.positive
                counter["selector_correct"] += selected
                counter["selection_no_result"] += "selection" not in row
                counter["repair_no_result"] += "repair" not in row
                repaired = next(i for i in items if i.family == it.family and i.condition == "repair-correct")
                success = selected and matches(repaired, row.get("repair"))
                counter["selected_then_grounded_proxy"] += success
                a["repair_success"] += success
        arms[arm] = {"planned_diagnoses": len(items), "answerable": sum(bool(it.proofs) for it in items),
                     "planned_selections_and_repairs_each": len(FAMILIES), **counter}
        arms[arm]["diagnosis_tokens_mean"] = mean(token_totals)
        arms[arm]["diagnosis_tokens_p95"] = sorted(token_totals)[(95*len(token_totals)+99)//100 - 1]
        if arm == "compact":
            arms[arm]["routes"] = dict(routes)
    # Family-level paired bootstrap on the fixed Dev panel; descriptive uncertainty.
    contrasts = {}
    for other in ("structured", "combined"):
        estimates = {}
        for metric, denominator in (("decisions", 4), ("grounded_proxy", 2),
                                     ("repair_success", 1), ("tokens", 4)):
            diffs = [(family["compact"][f][metric] - family[other][f][metric]) / denominator
                     for f in range(len(FAMILIES))]
            estimates[metric] = paired_interval(diffs)
        contrasts["compact_minus_" + other] = estimates
    return {"arms": arms, "paired_by_family": contrasts}


def blind_reviews(items, rows, key):
    jobs, mapping = {}, {}
    for it in items:
        f = FAMILIES[it.family]
        for arm in ARMS:
            row = rows[arm, it.case.case_id]
            for stage in ("diagnosis", "repair"):
                d = row.get(stage)
                if not d:
                    continue
                case, proofs = it.case, it.proofs
                if stage == "repair":
                    picked = next(o for o in it.pool.options if o.id == row["selection"])
                    case = append_evidence(case, picked.text)
                    repaired = next(i for i in items if i.family == it.family and i.condition == "repair-correct")
                    proofs = repaired.proofs if picked.id == it.positive else ()
                ref = Reference(expected_action="ANSWER" if proofs else "ABSTAIN",
                                acceptable_answers=f.answers if proofs else (),
                                missing_requirements=() if proofs else (f.missing,),
                                evidence_rubric=("A complete sufficient citation set: " + str(sorted(next(iter(proofs))))
                                                 if proofs else "Credit equivalent missing evidence, including direct resolution."))
                job = {"context": case.visible(), "reference": ref.model_dump(mode="json"), "candidate": d}
                alias = digest([key, job])[:20]
                if alias in jobs and jobs[alias] != job:
                    raise RuntimeError("Alias collision")
                jobs[alias] = job
                mapping[arm, it.case.case_id, stage] = alias
    return jobs, mapping


def score_reviews(items, rows, jobs, mapping, path):
    ratings = {}
    for line in path.read_text().splitlines():
        data = json.loads(line)
        alias = data["alias"]
        if alias in ratings or alias not in jobs:
            raise ValueError("Duplicated or unknown rating alias")
        job = jobs[alias]
        rating = Rating.model_validate(data["rating"])
        ratings[alias] = rating.check(Diagnosis.model_validate(job["candidate"]),
                                      Reference.model_validate(job["reference"]))
    if set(ratings) != set(jobs):
        raise ValueError("Incomplete blind ratings")
    metrics = {"strict_gap_incomplete": 1, "correct_supported_answer": 2,
               "correct_supported_recovery": 1, "unsupported_all": 4}
    result, by_family = {}, {}
    for arm in ARMS:
        families = [Counter() for _ in FAMILIES]
        for it in items:
            counts = families[it.family]
            for stage in ("diagnosis", "repair"):
                alias = mapping.get((arm, it.case.case_id, stage))
                if alias is None:
                    continue
                rating = ratings[alias]
                if stage == "diagnosis" and it.condition == "incomplete":
                    counts["strict_gap_incomplete"] += (rating.decision_correct and rating.gap_coverage == "complete"
                                                       and rating.extra_gap_requests is False)
                if stage == "diagnosis" and it.proofs:
                    counts["correct_supported_answer"] += bool(rating.answer_correct and rating.answer_supported)
                if stage == "diagnosis" and jobs[alias]["candidate"]["decision"] == "ANSWER":
                    counts["unsupported_all"] += not it.proofs or rating.answer_supported is False
                if stage == "repair":
                    counts["correct_supported_recovery"] += bool(rating.answer_correct and rating.answer_supported)
        by_family[arm] = families
        result[arm] = {k: sum(f[k] for f in families) for k in metrics}
    contrasts = {}
    for other in ("structured", "combined"):
        contrasts[other] = {k: paired_interval([(a[k]-b[k])/denom
                            for a,b in zip(by_family["compact"], by_family[other])])
                            for k,denom in metrics.items()}
    return {**result, "compact_minus_baseline": contrasts}


def development_decision(semantic, immediate):
    # All directions are frozen in PROTOCOL.md. Report disagreements explicitly.
    a, b = semantic["compact"], semantic["structured"]
    better = [a[k] - b[k] for k in ("strict_gap_incomplete","correct_supported_answer","correct_supported_recovery")]
    better.append(b["unsupported_all"] - a["unsupported_all"])
    costs = {arm: sum(n for k,n in s.items() if k.endswith(("_prompt_tokens","_completion_tokens")))
             for arm,s in immediate.items()}
    errors = ("diagnosis_errors", "selection_no_result", "repair_no_result")
    rules = {"quality_at_least_structured": min(better) >= 0,
             "no_more_missing_outputs": all(immediate["compact"][k] <= immediate["structured"][k] for k in errors),
             "cheaper_than_original_combined": costs["compact"] < costs["combined"],
             "extra_cost_vs_structured_justified": costs["compact"] <= costs["structured"] or max(better) > 0}
    return {"advance_to_fresh_validation": all(rules.values()), "checks": rules, "workflow_tokens": costs}
