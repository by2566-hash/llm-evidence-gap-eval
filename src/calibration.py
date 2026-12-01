"""Compare two sets of grades for the same preselected development outputs."""

import argparse
from collections import Counter
import json

from .evaluation import load_ratings, read_jsonl


FIELDS = (
    "decision_correct",
    "answer_correct",
    "answer_supported",
    "gap_coverage",
    "extra_gap_requests",
)


def agreement(jobs, human, judge):
    keys = [job["key"] for job in jobs]
    if len(keys) != len(set(keys)):
        raise ValueError("the calibration sample contains duplicate grading jobs")
    sample = set(keys)
    if (set(human) | set(judge)) - sample:
        raise ValueError("grades include outputs outside the calibration sample")
    paired = sorted(sample & human.keys() & judge.keys())
    results = {}
    for field in FIELDS:
        counts = Counter()
        applicability_disagreements = []
        both_inapplicable = 0
        disagreements = []
        for key in paired:
            left, right = getattr(human[key], field), getattr(judge[key], field)
            if left in (None, "not_applicable") or right in (None, "not_applicable"):
                if left == right:
                    both_inapplicable += 1
                else:
                    applicability_disagreements.append(key)
                continue
            counts[left, right] += 1
            if left != right:
                disagreements.append(key)
        n = sum(counts.values())
        agreed = sum(count for (a, b), count in counts.items() if a == b)
        human_totals, judge_totals = Counter(), Counter()
        for (a, b), count in counts.items():
            human_totals[a] += count
            judge_totals[b] += count
        chance_numerator = sum(
            count * judge_totals[label] for label, count in human_totals.items()
        )
        expected_scale = n * n - chance_numerator
        kappa = (
            (agreed * n - chance_numerator) / expected_scale if expected_scale else None
        )
        results[field] = {
            "both_applicable": n,
            "both_inapplicable": both_inapplicable,
            "agreed": agreed,
            "agreement_rate": agreed / n if n else None,
            "cohens_kappa": kappa,
            "confusion": [
                {"human": a, "judge": b, "n": count}
                for (a, b), count in sorted(counts.items())
            ],
            "value_disagreements": disagreements,
            "applicability_disagreements": applicability_disagreements,
        }
    return {
        "sampled_outputs": len(sample),
        "paired_outputs": len(paired),
        "missing_human": sorted(sample - human.keys()),
        "missing_judge": sorted(sample - judge.keys()),
        "fields": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", required=True, help="preselected Dev grading jobs in JSONL"
    )
    parser.add_argument(
        "--human", required=True, help="A/B/C-adjudicated output grades, keyed JSONL"
    )
    parser.add_argument(
        "--judge", required=True, help="model output grades, keyed JSONL"
    )
    args = parser.parse_args()
    result = agreement(
        read_jsonl(args.jobs),
        load_ratings(read_jsonl(args.human)),
        load_ratings(read_jsonl(args.judge)),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
