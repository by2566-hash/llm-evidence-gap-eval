"""Compare two sets of grades for the same preselected development outputs."""

import argparse
from collections import Counter
import json
import sys

from .evaluation import load_ratings, read_jsonl


FIELDS = (
    "decision_correct",
    "answer_correct",
    "answer_supported",
    "gap_coverage",
    "extra_gap_requests",
)

# Higher rank = more favorable/lenient grade toward the evaluated candidate.
LENIENCY_RANK = {
    "decision_correct": {False: 0, True: 1},
    "answer_correct": {False: 0, True: 1},
    "answer_supported": {False: 0, True: 1},
    "gap_coverage": {"none": 0, "partial": 1, "complete": 2},
    "extra_gap_requests": {True: 0, False: 1},
}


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
        ranks = LENIENCY_RANK[field]
        judge_lenient = sum(
            count for (a, b), count in counts.items() if ranks[b] > ranks[a]
        )
        judge_strict = sum(
            count for (a, b), count in counts.items() if ranks[b] < ranks[a]
        )
        net_leniency_bias = (judge_lenient - judge_strict) / n if n else None
        results[field] = {
            "both_applicable": n,
            "both_inapplicable": both_inapplicable,
            "agreed": agreed,
            "agreement_rate": agreed / n if n else None,
            "cohens_kappa": kappa,
            "directional_bias": {
                "judge_lenient": judge_lenient,
                "judge_strict": judge_strict,
                "net_leniency_bias": net_leniency_bias,
            },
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


def check_gates(
    result,
    *,
    min_kappa=None,
    require_zero_applicability_disagreements=False,
    max_abs_bias=None,
):
    """Return gate violation messages; empty list means all requested gates pass."""
    violations = []
    if (
        min_kappa is not None
        or require_zero_applicability_disagreements
        or max_abs_bias is not None
    ):
        if result["paired_outputs"] == 0:
            violations.append("no paired outputs (paired_outputs == 0)")
        if result["missing_human"] or result["missing_judge"]:
            violations.append(
                f"incomplete calibration pairing: missing_human={len(result['missing_human'])}, "
                f"missing_judge={len(result['missing_judge'])}"
            )
    for field, stats in result["fields"].items():
        if (
            require_zero_applicability_disagreements
            and stats["applicability_disagreements"]
        ):
            violations.append(
                f"{field}: {len(stats['applicability_disagreements'])} applicability disagreements"
            )
        if max_abs_bias is not None:
            bias = stats["directional_bias"]["net_leniency_bias"]
            if stats["both_applicable"] == 0 or bias is None:
                violations.append(
                    f"{field}: both_applicable == 0 (cannot verify max_abs_bias={max_abs_bias:.4f})"
                )
            elif abs(bias) > max_abs_bias:
                violations.append(
                    f"{field}: |net_leniency_bias|={abs(bias):.4f} > max_abs_bias={max_abs_bias:.4f} "
                    f"(lenient={stats['directional_bias']['judge_lenient']}, "
                    f"strict={stats['directional_bias']['judge_strict']})"
                )
        if min_kappa is not None:
            if stats["both_applicable"] == 0:
                violations.append(
                    f"{field}: both_applicable == 0 (cannot verify min_kappa={min_kappa:.4f})"
                )
                continue
            kappa = stats["cohens_kappa"]
            if kappa is None:
                violations.append(
                    f"{field}: undefined cohens_kappa (single-class degenerate, agreement_rate={stats['agreement_rate']})"
                )
            elif kappa < min_kappa:
                violations.append(
                    f"{field}: cohens_kappa={kappa:.4f} < min_kappa={min_kappa:.4f}"
                )
    return violations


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
    parser.add_argument(
        "--min-kappa",
        type=float,
        default=None,
        help="optional gate: fail with non-zero exit if any applicable field has Cohen's kappa below threshold",
    )
    parser.add_argument(
        "--require-zero-applicability-disagreements",
        action="store_true",
        help="optional gate: fail with non-zero exit if any field has applicability disagreements",
    )
    parser.add_argument(
        "--max-abs-bias",
        type=float,
        default=None,
        help="optional gate: fail with non-zero exit if any field's |net_leniency_bias| exceeds threshold",
    )
    args = parser.parse_args()
    result = agreement(
        read_jsonl(args.jobs),
        load_ratings(read_jsonl(args.human)),
        load_ratings(read_jsonl(args.judge)),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    violations = check_gates(
        result,
        min_kappa=args.min_kappa,
        require_zero_applicability_disagreements=args.require_zero_applicability_disagreements,
        max_abs_bias=args.max_abs_bias,
    )
    if violations:
        print("Calibration gate failed: " + "; ".join(violations), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
