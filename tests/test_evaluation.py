import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation import (
    CONDITIONS,
    approved_families,
    load_ratings,
    report,
    scope_for,
)


def family(qid, flags=(), group=None):
    return dict(
        qid=qid,
        case_ids={c: f"{qid}-{c}" for c in CONDITIONS},
        flags=list(flags),
        positive="ok",
        split="development",
        group_keys=[group or qid],
    )


def trial(
    f, cond, method="direct", decision="ANSWER", mode="none", option="ok", failed=False
):
    row = dict(
        case_id=f["case_ids"][cond],
        method=method,
        profile="profile0",
        repair_mode=mode,
        run_id=f"{method}-{cond}-{f['qid']}",
        input_sha256="blindcontext",
        diagnosis={"decision": decision},
        stages={
            "diagnosis": {"status": "VALID"},
            "selection": {"status": "NOT_REQUESTED"},
            "repair": {"status": "NOT_REQUESTED"},
        },
    )
    if mode != "none":
        if mode == "selector":
            row["with_gap"] = True
            row["selection"] = option
            row["stages"]["selection"]["status"] = "VALID"
        else:
            row["oracle_option_id"] = option
        row["stages"]["repair"]["status"] = "ERROR" if failed else "VALID"
        row["pool_sha256"] = "pool"
        if not failed:
            row["repair"] = {"decision": "ANSWER"}
    return row


def core(f):
    act = {
        c: "ABSTAIN" if c in {"incomplete", "repair-ineffective"} else "ANSWER"
        for c in CONDITIONS
    }
    scope, expected = scope_for(
        {
            "approved_uses": "core_four_conditions",
            "decisions_by_condition": json.dumps(act),
        }
    )
    return (scope, expected, {f["positive"]})


class Metrics(unittest.TestCase):
    def test_scopes_and_prespecified_sensitivity(self):
        film = family("film", ["lexical_overlap_hit"])
        german = family("german")
        policy = family("policy", ["ambiguous"])
        decisions = {
            "film": core(film),
            "german": ({"diagnosis:complete"}, {"complete": "ANSWER"}, set()),
            "policy": ({"calibration_only"}, {}, set()),
        }
        approved, group = approved_families(
            [film, german, policy], decisions, "development"
        )
        self.assertEqual({f["qid"] for f in approved}, {"film", "german"})
        arms = {"direct": ("direct", []), "combined": ("combined", [])}
        table, jobs = report(approved, group, arms, {}, ("direct", "combined"))
        self.assertFalse(jobs)
        all_methods = table["all_adjudicated"]["arms"]
        self.assertEqual(all_methods["direct"]["metrics"]["coverage"]["denominator"], 5)
        self.assertNotIn(
            "mechanism:four_hop",
            table["all_adjudicated"]["approved_uses_by_family"]["film"],
        )
        self.assertEqual(
            all_methods["direct"]["metrics"]["gap_id_strict"]["pending"], 2
        )
        self.assertIsNone(
            all_methods["direct"]["metrics"]["selection_accuracy"]["rate"]
        )
        secondary = table["without_preflagged"]
        self.assertEqual(secondary["qids"], ["german"])
        self.assertEqual(
            secondary["arms"]["direct"]["metrics"]["selection_accuracy"]["denominator"],
            0,
        )
        self.assertIsNone(secondary["paired"]["selection_accuracy"]["right_minus_left"])

    def test_actual_metrics_retries_and_output_bound_ratings(self):
        f = family("f")
        approved, group = approved_families([f], {"f": core(f)}, "development")
        direct = [
            trial(f, "complete"),
            trial(f, "repair-correct", decision="ABSTAIN"),
            trial(f, "repair-ineffective"),
            trial(f, "incomplete", decision="ABSTAIN", mode="oracle"),
            trial(f, "incomplete", decision="ABSTAIN", mode="selector", failed=True),
        ]
        args = (approved, group, {"direct": ("direct", direct)})
        incomplete, jobs = report(*args, {})
        metrics = incomplete["all_adjudicated"]["arms"]["direct"]["metrics"]
        self.assertEqual(metrics["selection_accuracy"]["rate"], 1)
        self.assertEqual(metrics["supported_recovery_selector"]["rate"], 0)
        self.assertIsNone(metrics["gap_id_strict"]["rate"])
        self.assertIsNone(metrics["supported_recovery_oracle"]["rate"])
        self.assertTrue(all(x["input_sha256"] == "blindcontext" for x in jobs.values()))
        self.assertTrue(
            all(
                x["pool_sha256"] == "pool"
                for x in jobs.values()
                if x["stage"] == "repair"
            )
        )
        data = []
        for job in jobs.values():
            abstains = job["candidate"]["decision"] == "ABSTAIN"
            gap = abstains and job["case_id"] == f["case_ids"]["incomplete"]
            data.append(
                dict(
                    key=job["key"],
                    rating=dict(
                        decision_correct=True,
                        answer_correct=None if abstains else True,
                        answer_supported=None if abstains else True,
                        gap_coverage="complete" if gap else "not_applicable",
                        extra_gap_requests=True if gap else None,
                        justification="fixture",
                    ),
                )
            )
        direct.append(trial(f, "incomplete", decision="ABSTAIN", mode="selector"))
        table, newjobs = report(*args, load_ratings(data))
        a = table["all_adjudicated"]["arms"]["direct"]
        m = a["metrics"]
        self.assertEqual(
            newjobs, jobs
        )  # same answerer, same evidence and same candidate
        self.assertEqual(
            [
                m[s]["rate"]
                for s in ("coverage", "unsupported_all", "unsupported_given_answer")
            ],
            [0.5, 0.25, 0.5],
        )
        self.assertEqual(
            [m[s]["rate"] for s in ("gap_id_strict", "gap_id_recall")], [0, 0.5]
        )
        self.assertEqual(
            [
                m[s]["rate"]
                for s in ("supported_recovery_oracle", "supported_recovery_selector")
            ],
            [1, 1],
        )
        self.assertEqual(
            a["attempt_stage_statuses"]["repair_selector"], {"ERROR": 1, "VALID": 1}
        )
        self.assertEqual(m["unnecessary_abstention_repair_correct"]["rate"], 1)

    def test_shared_group_pair_and_conflicting_retries(self):
        families = [
            family("x", group="common"),
            family("y", group="common"),
            family("z"),
        ]
        approved, g = approved_families(
            families, {f["qid"]: core(f) for f in families}, "development"
        )
        left = [trial(f, "incomplete", mode="selector", option="no") for f in families]
        right = [
            trial(f, "incomplete", method="combined", mode="selector") for f in families
        ]
        table, _ = report(
            approved,
            g,
            {"left": ("direct", left), "right": ("combined", right)},
            {},
            ("left", "right"),
            100,
        )
        comp = table["all_adjudicated"]["paired"]["selection_accuracy"]
        self.assertEqual(
            (comp["clusters_observed"], comp["planned_pairs"], comp["right_only_1"]),
            (2, 3, 3),
        )
        self.assertEqual(comp["group_bootstrap_95"], [1, 1])
        self.assertEqual(comp["right_minus_left"], 1)
        left.append(trial(families[0], "incomplete", mode="selector", option="ok"))
        with self.assertRaisesRegex(ValueError, "conflicting successful"):
            report(approved, g, {"left": ("direct", left)}, {})
