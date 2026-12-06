import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from src.evaluation import (
    CONDITIONS,
    approved_families,
    human_decisions,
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

    def test_gap_id_strict_incomplete_and_selector_denominator(self):
        f1 = family("f1")
        f2 = family("f2")
        f3 = family("f3")
        approved, group = approved_families(
            [f1, f2, f3], {f["qid"]: core(f) for f in (f1, f2, f3)}, "development"
        )
        # f1: incomplete abstains strictly; repair-ineffective wrongly answers
        # f2: incomplete wrongly answers (no valid gap explanation) -> selector runs with_gap=True
        # f3: diagnosis errors -> selection BLOCKED, must still count in selection denominator
        f3_err = {
            "case_id": f3["case_ids"]["incomplete"],
            "method": "combined",
            "profile": "p_revoke",
            "allow_edit": False,
            "repair_mode": "selector",
            "with_gap": True,
            "run_id": "combined-incomplete-f3",
            "input_sha256": "blindcontext",
            "stages": {
                "diagnosis": {"status": "ERROR"},
                "selection": {"status": "BLOCKED"},
                "repair": {"status": "BLOCKED"},
            },
        }
        rows_combined = [
            trial(f1, "incomplete", method="combined", decision="ABSTAIN", mode="selector"),
            trial(f1, "repair-ineffective", method="combined", decision="ANSWER"),
            trial(f2, "incomplete", method="combined", decision="ANSWER", mode="selector", option="ok"),
            f3_err,
        ]
        for r in rows_combined:
            r["profile"] = "p_revoke"
            r["allow_edit"] = False
        rows_certify = [
            trial(f1, "incomplete", method="certify_fixed", decision="ABSTAIN", mode="selector", option="wrong"),
            trial(f1, "repair-ineffective", method="certify_fixed", decision="ABSTAIN"),
            trial(f2, "incomplete", method="certify_fixed", decision="ABSTAIN", mode="selector", option="wrong"),
            trial(f3, "incomplete", method="certify_fixed", decision="ABSTAIN", mode="selector", option="wrong"),
        ]
        for r in rows_certify:
            r["profile"] = "p_certify"
        _, jobs = report(
            approved,
            group,
            {
                "Certify-Fixed": ("certify_fixed", rows_certify),
                "Combined (--revoke-only)": ("combined", rows_combined),
            },
            {},
            ("Certify-Fixed", "Combined (--revoke-only)"),
        )
        ratings_list = []
        for job in jobs.values():
            abstains = job["candidate"]["decision"] == "ABSTAIN"
            ratings_list.append(
                dict(
                    key=job["key"],
                    rating=dict(
                        decision_correct=abstains,
                        answer_correct=None if abstains else False,
                        answer_supported=None if abstains else False,
                        gap_coverage="complete" if abstains else "not_applicable",
                        extra_gap_requests=False if abstains else None,
                        justification="fixture",
                    ),
                )
            )
        table, _ = report(
            approved,
            group,
            {
                "Certify-Fixed": ("certify_fixed", rows_certify),
                "Combined (--revoke-only)": ("combined", rows_combined),
            },
            load_ratings(ratings_list),
            ("Certify-Fixed", "Combined (--revoke-only)"),
        )
        comb = table["all_adjudicated"]["arms"]["Combined (--revoke-only)"]["metrics"]
        # f1 ok, f2 ANSWER (False), f3 ERROR (False) -> 1/3 on incomplete;
        # f1 repair-ineffective ANSWER (False) -> 1/4 on pooled gap_id_strict (with f2/f3 repair-ineffective MISSING -> check pending=2)
        self.assertEqual(comb["gap_id_strict_incomplete"]["denominator"], 3)
        self.assertEqual(comb["gap_id_strict_incomplete"]["pending"], 0)
        self.assertAlmostEqual(comb["gap_id_strict_incomplete"]["rate"], 1 / 3)
        # Selector denominator includes all 3 approved selection items (f1, f2 ANSWER, f3 BLOCKED)
        self.assertEqual(comb["selection_accuracy"]["denominator"], 3)
        self.assertEqual(comb["selection_accuracy"]["numerator_confirmed"], 2)
        self.assertAlmostEqual(comb["selection_accuracy"]["rate"], 2 / 3)
        # Mixing allow_edit within one arm is rejected
        mixed = [
            trial(f1, "incomplete", method="combined", decision="ABSTAIN"),
            {**trial(f2, "incomplete", method="combined", decision="ABSTAIN"), "allow_edit": False},
        ]
        mixed[0]["allow_edit"] = True
        with self.assertRaisesRegex(ValueError, "mixed model profiles"):
            report(approved, group, {"bad": ("combined", mixed)}, {})


class ReviewImport(unittest.TestCase):
    def test_empty_forms_cannot_approve_a_family_then_read_a_real_subset(self):
        # Build data in a temporary folder using the actual distribution templates.
        from step2.build_reviewer_packets import make_packets

        preview = Path(__file__).resolve().parents[1] / "step2/preview"
        families = json.loads((preview / "owner/key.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            make_packets(preview, p)
            with ZipFile(p / "C_hold_followups.zip") as z:
                z.extractall(p)
            batch = {"crosswalk": "crosswalk.csv", "adjudication_c": "adjudication.csv"}
            for ab in ("A", "B"):
                batch["review_" + ab.lower()] = {}
                for phase in ("first_pass", "selection", "variants"):
                    target = f"{ab}_{phase}.csv"
                    with ZipFile(p / f"{ab}_{phase}.zip") as z:
                        (p / target).write_bytes(z.read("ratings.csv"))
                    batch["review_" + ab.lower()][phase] = target
            conf = p / "approvals.json"
            conf.write_text(json.dumps({"key_sha256": "sha", "batches": [batch]}))
            self.assertFalse(human_decisions(conf, families, "sha"))
            with self.assertRaisesRegex(ValueError, "frozen"):
                human_decisions(conf, families, "changed")

            def edit(name, predicate, fields):
                file = p / name
                with file.open(encoding="utf-8-sig", newline="") as h:
                    reader = csv.DictReader(h)
                    rows = list(reader)
                    fields0 = reader.fieldnames
                for row in rows:
                    if predicate(row):
                        row.update(fields)
                with file.open("w", newline="", encoding="utf-8-sig") as h:
                    w = csv.DictWriter(h, fieldnames=fields0)
                    w.writeheader()
                    w.writerows(rows)

            qid = next(f["qid"] for f in families if f["qid"].startswith("4hop3"))
            links = list(
                csv.DictReader(
                    io.StringIO((p / "crosswalk.csv").read_text(encoding="utf-8-sig"))
                )
            )
            ids = {
                ab: next(
                    link["review_id"]
                    for link in links
                    if link["qid"] == qid
                    and link["reviewer"] == ab
                    and link["phase"] == "first_pass"
                )
                for ab in ("A", "B")
            }
            edit(
                "adjudication.csv",
                lambda r: r["qid"] == qid,
                dict(
                    A_first_pass_id=ids["A"],
                    B_first_pass_id=ids["B"],
                    final_disposition="APPROVED",
                    approved_uses="diagnosis:complete",
                    decisions_by_condition='{"complete":"ANSWER"}',
                    reason="fixture",
                    source_span_ids="P1.S1",
                ),
            )
            with self.assertRaises(ValueError):
                human_decisions(conf, families, "sha")
            for ab in ("A", "B"):
                for phase in ("first_pass", "variants"):
                    edit(
                        f"{ab}_{phase}.csv",
                        lambda r: True,
                        dict(
                            decision="ANSWER",
                            known_facts_and_span_ids="P1.S1 fixture",
                            prior_exposure="NO",
                        ),
                    )
            result = human_decisions(conf, families, "sha")
            self.assertEqual(result[qid][0], {"diagnosis:complete"})
            # Same human records cannot authorize a selector until both option
            # reviews and the three C-confirmed repair conditions are available.
            positive = next(f["positive"] for f in families if f["qid"] == qid)
            decisions = {
                "incomplete": "ABSTAIN",
                "complete": "ANSWER",
                "repair-ineffective": "ABSTAIN",
                "repair-correct": "ANSWER",
            }
            edit(
                "adjudication.csv",
                lambda r: r["qid"] == qid,
                dict(
                    approved_uses="core_four_conditions",
                    effective_option_ids=positive,
                    decisions_by_condition=json.dumps(decisions),
                ),
            )
            with self.assertRaisesRegex(ValueError, "selection review"):
                human_decisions(conf, families, "sha")
            for ab in ("A", "B"):
                edit(
                    f"{ab}_selection.csv",
                    lambda r: True,
                    dict(
                        preferred_option="A",
                        all_effective_options="A",
                        evidence_and_reason="source-linked fixture",
                    ),
                )
            result = human_decisions(conf, families, "sha")
            self.assertEqual(result[qid][2], {positive})
            self.assertIn("recovery:oracle", result[qid][0])
            edit(
                "A_first_pass.csv",
                lambda r: r["review_id"] == ids["A"],
                dict(prior_exposure="YES"),
            )
            with self.assertRaisesRegex(ValueError, "independence"):
                human_decisions(conf, families, "sha")

    def test_prior_exposure_notes_and_multi_effective_options(self):
        from step2.build_reviewer_packets import make_packets

        preview = Path(__file__).resolve().parents[1] / "step2/preview"
        families = json.loads((preview / "owner/key.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            make_packets(preview, p)
            with ZipFile(p / "C_hold_followups.zip") as z:
                z.extractall(p)
            batch = {"crosswalk": "crosswalk.csv", "adjudication_c": "adjudication.csv"}
            for ab in ("A", "B"):
                batch["review_" + ab.lower()] = {}
                for phase in ("first_pass", "selection", "variants"):
                    target = f"{ab}_{phase}.csv"
                    with ZipFile(p / f"{ab}_{phase}.zip") as z:
                        (p / target).write_bytes(z.read("ratings.csv"))
                    batch["review_" + ab.lower()][phase] = target
            conf = p / "approvals.json"
            conf.write_text(json.dumps({"key_sha256": "sha", "batches": [batch]}))

            def edit(name, predicate, fields):
                file = p / name
                with file.open(encoding="utf-8-sig", newline="") as h:
                    reader = csv.DictReader(h)
                    rows = list(reader)
                    fields0 = reader.fieldnames
                for row in rows:
                    if predicate(row):
                        row.update(fields)
                with file.open("w", newline="", encoding="utf-8-sig") as h:
                    w = csv.DictWriter(h, fieldnames=fields0)
                    w.writeheader()
                    w.writerows(rows)

            qid = next(f["qid"] for f in families if f["qid"].startswith("4hop3"))
            links = list(
                csv.DictReader(
                    io.StringIO((p / "crosswalk.csv").read_text(encoding="utf-8-sig"))
                )
            )
            ids = {
                ab: next(
                    link["review_id"]
                    for link in links
                    if link["qid"] == qid
                    and link["reviewer"] == ab
                    and link["phase"] == "first_pass"
                )
                for ab in ("A", "B")
            }
            sel_a = next(
                link
                for link in links
                if link["qid"] == qid
                and link["reviewer"] == "A"
                and link["phase"] == "selection"
            )
            multi_opts = f"{sel_a['A']}, {sel_a['B']}"
            decisions = {
                "incomplete": "ABSTAIN",
                "complete": "ANSWER",
                "repair-ineffective": "ABSTAIN",
                "repair-correct": "ANSWER",
            }
            edit(
                "adjudication.csv",
                lambda r: r["qid"] == qid,
                dict(
                    A_first_pass_id=ids["A"],
                    B_first_pass_id=ids["B"],
                    final_disposition="APPROVED",
                    approved_uses="core_four_conditions",
                    effective_option_ids=multi_opts,
                    decisions_by_condition=json.dumps(decisions),
                    reason="multi-option fixture",
                    source_span_ids="P1.S1",
                ),
            )
            for ab in ("A", "B"):
                for phase in ("first_pass", "variants"):
                    edit(
                        f"{ab}_{phase}.csv",
                        lambda r: True,
                        dict(
                            decision="ABSTAIN",
                            known_facts_and_span_ids="P1.S1 fixture",
                            prior_exposure="No, 但是我知道阿尔巴尼亚以前是一个共产主义国家"
                            if ab == "A" and phase == "first_pass"
                            else "NO",
                        ),
                    )
                edit(
                    f"{ab}_selection.csv",
                    lambda r: True,
                    dict(
                        preferred_option="A",
                        all_effective_options="A, B",
                        evidence_and_reason="source-linked multi-option",
                    ),
                )
            result = human_decisions(conf, families, "sha")
            self.assertEqual(result[qid][2], {sel_a["A"], sel_a["B"]})

            for bad_pe in ("YES", "Yes, prior knowledge", "NONE", "MAYBE", ""):
                edit(
                    "A_first_pass.csv",
                    lambda r: r["review_id"] == ids["A"],
                    dict(prior_exposure=bad_pe),
                )
                with self.subTest(prior_exposure=bad_pe), self.assertRaisesRegex(
                    ValueError, "independence"
                ):
                    human_decisions(conf, families, "sha")
