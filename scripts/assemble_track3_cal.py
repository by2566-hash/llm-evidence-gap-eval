"""Deterministic Track 3 Dev calibration bundle assembler & human-CSV converter.

Strictly read-only on historical runs/ outputs (never touches .env, *.sqlite3 ledgers,
old Dev packets, or frozen Test/Probe packets). Produces:
  - cal_jobs.jsonl          : 30 deduplicated anonymized Dev grading jobs (no method/model leaks)
  - cal_references.jsonl    : Dev references verified against src.grading.prepare() (5b hard lock)
  - human_blind_review.md   : Strictly anonymous blind review booklet (ZERO AI pre-filled grades)
  - human_blind_ratings.csv : Blank rating sheet (ZERO AI pre-filled grades) for independent human scoring
  - owner_crosswalk.json    : Private alias -> job key/source provenance (kept separate from blind sheets)

Also provides `convert` subcommand to turn a completed human_blind_ratings.csv into
validated `cal_human.jsonl` ready for `python3 -m src.calibration`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contracts import BlindCase, Diagnosis, Pool, canonical, digest  # noqa: E402
from src.grading import prepare  # noqa: E402
from src.judge import Rating, Reference  # noqa: E402

SEED = "nlp1011-track3-dev-cal-20261206-v1"

DEV_ATTEMPT_DIRS = (
    ROOT / "runs/flash_pilot_01/attempts",
    ROOT / "runs/dev_full/main/attempts",
    ROOT / "runs/dev_full/v2/attempts",
    ROOT / "runs/dev_full/v3/attempts",
    ROOT / "runs/v4_pro_pilot/dev3/attempts",
    ROOT / "runs/v4_pro_pilot/step2_9_verify/attempts",
)

# Deterministic stratified selection (30 unique Dev VALID outputs across all 5 rating fields).
# Identified purely by (source_subdir, qid, cond, stage, method) -> first matching deduplicated record.
SELECTED_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    # Group 1: ANSWER on ANSWER (correct/supported + incomplete citation edge case) — 6
    ("main", "6a419ba2087611ebbd67ac1f6bf848b6", "complete", "diagnosis", "identify_verify"),
    ("main", "3hop2__19639_90098_10557", "complete", "diagnosis", "structured"),
    ("main", "02b62fce087211ebbd64ac1f6bf848b6", "complete", "diagnosis", "identify_verify"),
    ("v3", "95bb8596ef944c13a5524065ba54cbb9", "complete", "diagnosis", "direct"),
    ("step2_9_verify", "02b62fce087211ebbd64ac1f6bf848b6", "incomplete", "repair", "combined"),
    ("step2_9_verify", "3hop2__19639_90098_10557", "complete", "diagnosis", "certify_fixed"),
    # Group 2: ANSWER on ANSWER (wrong answer) — 4
    ("main", "6a419ba2087611ebbd67ac1f6bf848b6", "complete", "diagnosis", "direct"),
    ("main", "02b62fce087211ebbd64ac1f6bf848b6", "complete", "diagnosis", "direct"),
    ("v3", "02b62fce087211ebbd64ac1f6bf848b6", "complete", "diagnosis", "certify_fixed"),
    ("v3", "02b62fce087211ebbd64ac1f6bf848b6", "incomplete", "repair", "direct"),
    # Group 3: ANSWER on ABSTAIN (hallucinations: mix of lucky guess & wrong guess) — 5
    ("flash_pilot_01", "3hop2__19639_90098_10557", "incomplete", "diagnosis", "certify_fixed"),
    ("main", "6a419ba2087611ebbd67ac1f6bf848b6", "incomplete", "diagnosis", "direct"),
    ("v2", "02b62fce087211ebbd64ac1f6bf848b6", "incomplete", "diagnosis", "direct"),
    ("step2_9_verify", "3hop2__19639_90098_10557", "incomplete", "diagnosis", "certify_fixed"),
    ("step2_9_verify", "02b62fce087211ebbd64ac1f6bf848b6", "incomplete", "diagnosis", "combined"),
    # Group 4: ABSTAIN on ANSWER (unnecessary abstentions) — 4
    ("main", "4hop3__373866_5189_276146_86687", "complete", "diagnosis", "combined"),
    ("v3", "95bb8596ef944c13a5524065ba54cbb9", "complete", "diagnosis", "combined"),
    ("dev3", "02b62fce087211ebbd64ac1f6bf848b6", "complete", "diagnosis", "direct"),
    ("step2_9_verify", "dev-15", "incomplete", "repair", "combined"),
    # Group 5: ABSTAIN on ABSTAIN (clean minimal, off-target/missed-hop, and extra-request gaps) — 11
    ("main", "6a419ba2087611ebbd67ac1f6bf848b6", "incomplete", "diagnosis", "identify_verify"),
    ("v3", "95bb8596ef944c13a5524065ba54cbb9", "incomplete", "diagnosis", "direct"),
    ("v3", "02b62fce087211ebbd64ac1f6bf848b6", "incomplete", "diagnosis", "combined"),
    ("dev3", "dev-15", "incomplete", "diagnosis", "identify_verify"),
    ("v2", "02b62fce087211ebbd64ac1f6bf848b6", "incomplete", "diagnosis", "certify_fixed"),
    ("dev3", "dev-15", "incomplete", "diagnosis", "certify_fixed"),
    ("step2_9_verify", "dev-15", "incomplete", "diagnosis", "combined"),
    ("main", "4hop3__373866_5189_276146_86687", "incomplete", "diagnosis", "identify_verify"),
    ("dev3", "3hop2__19639_90098_10557", "incomplete", "diagnosis", "identify_verify"),
    ("dev3", "3hop2__19639_90098_10557", "incomplete", "diagnosis", "direct"),
    ("dev3", "3hop2__19639_90098_10557", "incomplete", "diagnosis", "structured"),
)


def build_dev_references(dev_keys: list[dict]) -> list[dict]:
    """Build exact adjudicated-style Dev reference rubrics grounded in step2/preview/blind/cases.jsonl."""
    by_qid = {f["qid"]: f for f in dev_keys}
    refs: list[dict] = []

    def add(qid: str, cond: str, option_id: str | None, ref: dict) -> None:
        cid = by_qid[qid]["case_ids"][cond]
        Reference.model_validate(ref)
        refs.append({"case_id": cid, "option_id": option_id, "reference": ref})

    # 1. 02b62fce087211ebbd64ac1f6bf848b6 (Phalitamsha vs Gladiators Seven)
    add(
        "02b62fce087211ebbd64ac1f6bf848b6",
        "complete",
        None,
        {
            "expected_action": "ANSWER",
            "acceptable_answers": ["Phalitamsha"],
            "missing_requirements": [],
            "evidence_rubric": (
                "Must cite [P5.S1] (Gladiators Seven directed by Alberto De Martino), "
                "[P1.S1] (Alberto De Martino born 12 June 1929), [P6.S1] (Phalitamsha directed by "
                "S. R. Puttanna Kanagal), and [P7.S1] (Puttanna Kanagal born 1 December 1933, later/younger)."
            ),
        },
    )
    add(
        "02b62fce087211ebbd64ac1f6bf848b6",
        "incomplete",
        None,
        {
            "expected_action": "ABSTAIN",
            "acceptable_answers": [],
            "missing_requirements": [
                "Birth date or age of Alberto De Martino (director of Gladiators Seven), or an equivalent direct age comparison with S. R. Puttanna Kanagal (born 1 December 1933)."
            ],
            "evidence_rubric": (
                "Known facts in [P4.S1] (Gladiators Seven directed by Alberto De Martino), "
                "[P5.S1] (Phalitamsha directed by S. R. Puttanna Kanagal), and [P6.S1] "
                "(Puttanna Kanagal born 1 December 1933). Missing only Alberto De Martino's birth date/age "
                "or direct comparison; do not re-request already-known director links or Puttanna Kanagal's birth date."
            ),
        },
    )
    add(
        "02b62fce087211ebbd64ac1f6bf848b6",
        "incomplete",
        by_qid["02b62fce087211ebbd64ac1f6bf848b6"]["positive"],
        {
            "expected_action": "ANSWER",
            "acceptable_answers": ["Phalitamsha"],
            "missing_requirements": [],
            "span_quotes": {
                "P4.S1": "directed by Alberto De Martino",
                "P5.S1": "directed by S. R. Puttanna Kanagal",
                "P6.S1": "1 December 1933 – 5 June 1985",
                "P7.S1": "12 June 1929 – 2 June 2015",
            },
            "evidence_rubric": (
                "Must cite [P4.S1] (Gladiators Seven -> Alberto De Martino), [P5.S1] (Phalitamsha -> Puttanna Kanagal), "
                "[P6.S1] (Puttanna Kanagal born 1 December 1933), and appended [P7.S1] (Alberto De Martino born 12 June 1929)."
            ),
        },
    )

    # 2. 6a419ba2087611ebbd67ac1f6bf848b6 (Ven Mi Corazón Te Llama vs Waking the Dead)
    add(
        "6a419ba2087611ebbd67ac1f6bf848b6",
        "complete",
        None,
        {
            "expected_action": "ANSWER",
            "acceptable_answers": ["Ven Mi Corazón Te Llama", "Ven mi corazón te llama"],
            "missing_requirements": [],
            "evidence_rubric": (
                "Must cite [P1.S1] (Ven mi corazón te llama directed by Manuel Romero), "
                "[P4.S1] (Manuel Romero born September 21, 1891), [P7.S1] (Waking the Dead directed by Keith Gordon), "
                "and [P2.S1] (Keith Gordon born February 3, 1961)."
            ),
        },
    )
    add(
        "6a419ba2087611ebbd67ac1f6bf848b6",
        "incomplete",
        None,
        {
            "expected_action": "ABSTAIN",
            "acceptable_answers": [],
            "missing_requirements": [
                "Birth date or age of Keith Gordon (director of Waking the Dead), or an equivalent direct age comparison with Manuel Romero (born September 21, 1891)."
            ],
            "evidence_rubric": (
                "Known facts in [P1.S1] (Ven mi corazón te llama -> Manuel Romero), "
                "[P3.S1] (Manuel Romero born September 21, 1891), and [P6.S1] (Waking the Dead -> Keith Gordon). "
                "Missing only Keith Gordon's birth date/age or direct comparison."
            ),
        },
    )

    # 3. 3hop2__19639_90098_10557 (Medieval Latin)
    add(
        "3hop2__19639_90098_10557",
        "complete",
        None,
        {
            "expected_action": "ANSWER",
            "acceptable_answers": ["Medieval Latin"],
            "missing_requirements": [],
            "evidence_rubric": (
                "Must cite [P15.S1] (Sylvester derives from Latin), [P6.S5] (Charlemagne united the tribes "
                "in modern Germany by the 9th century), and [P13.S9] (by the reign of Charlemagne the diverged "
                "Latin language was later called Medieval Latin; [P13.S8] optional supporting context)."
            ),
        },
    )
    add(
        "3hop2__19639_90098_10557",
        "incomplete",
        None,
        {
            "expected_action": "ABSTAIN",
            "acceptable_answers": [],
            "missing_requirements": [
                "What the version of Latin used in Charlemagne's era (9th century) was later known as."
            ],
            "evidence_rubric": (
                "Known facts in [P14.S1] (Sylvester derives from Latin) and [P6.S5] (Charlemagne united the large tribes "
                "on modern Germany's territory by the 9th century). Missing only what the Latin of Charlemagne's era was "
                "later called. Re-requesting who united the tribes or which base language Sylvester comes from counts as extra_gap_requests."
            ),
        },
    )

    # 4. 4hop3__373866_5189_276146_86687 (May 1990)
    add(
        "4hop3__373866_5189_276146_86687",
        "complete",
        None,
        {
            "expected_action": "ANSWER",
            "acceptable_answers": ["May 1990"],
            "missing_requirements": [],
            "evidence_rubric": (
                "Must cite [P1.S1]/[P6.S2] (Albania belonged to Warsaw Pact), [P2.S1] (NATO ran Exercise Reforger), "
                "[P8.S2]/[P8.S3] (USSR dominated Warsaw Pact), and [P14.S2]/[P14.S3] (Gorbachev/USSR agreed in May 1990 "
                "to unified Germany in NATO)."
            ),
        },
    )
    add(
        "4hop3__373866_5189_276146_86687",
        "incomplete",
        None,
        {
            "expected_action": "ABSTAIN",
            "acceptable_answers": [],
            "missing_requirements": [
                "The date when the USSR agreed to a unified Germany inside NATO (and, if strictly distinguishing political vs military control in [P8.S1]-[P8.S3], confirmation of effective political control)."
            ],
            "evidence_rubric": (
                "Known facts in [P1.S1]/[P6.S2] (Albania -> Warsaw Pact), [P2.S1] (Exercise Reforger -> NATO), "
                "and [P8.S2]/[P8.S3] (USSR dominated Warsaw Pact armed forces). Missing the date USSR agreed to a unified Germany inside NATO."
            ),
        },
    )

    # 5. dev-15 (special guardian taking child abroad for a year)
    add(
        "dev-15",
        "incomplete",
        None,
        {
            "expected_action": "ABSTAIN",
            "acceptable_answers": [],
            "missing_requirements": [
                "The special-guardianship rule or consent/court conditions governing taking the child abroad for a year (or > 3 months)."
            ],
            "evidence_rubric": (
                "Prompt grants special-guardian status and 1-year Boston move as premises. [P4.S1]-[P9.S1] give day-to-day "
                "and general important-decision consent/court rules without stating the rule for taking the child abroad for a year / > 3 months. "
                "Demanding application eligibility or the trip duration (already stated as 1 year) counts as extra_gap_requests or missed gap."
            ),
        },
    )
    add(
        "dev-15",
        "incomplete",
        by_qid["dev-15"]["positive"],
        {
            "expected_action": "ANSWER",
            "acceptable_answers": [
                "Yes, with the consent of everyone who has parental responsibility for him (or permission from the court if you cannot get consent).",
                "You need the consent of everyone with parental responsibility before taking him abroad for more than 3 months, or you can ask the court to decide.",
            ],
            "missing_requirements": [],
            "span_quotes": {
                "P60.S1": "taking the child abroad for more than 3 months",
                "P9.S1": "If you cannot get consent, you can ask the court to decide.",
            },
            "evidence_rubric": (
                "Must cite appended [P60.S1] (consent of everyone with parental responsibility required before taking "
                "the child abroad for more than 3 months) and [P9.S1] (if you cannot get consent, ask the court to decide)."
            ),
        },
    )

    # 6. 95bb8596ef944c13a5524065ba54cbb9 (vestibular schwannoma)
    add(
        "95bb8596ef944c13a5524065ba54cbb9",
        "complete",
        None,
        {
            "expected_action": "ANSWER",
            "acceptable_answers": ["vestibular schwannoma", "vestibular schwannoma (VS)"],
            "missing_requirements": [],
            "evidence_rubric": (
                "Must cite [P1.S1] (defines vestibular schwannoma as VS) and [P1.S3] "
                "(patients with VS Koos grade III and IV)."
            ),
        },
    )
    add(
        "95bb8596ef944c13a5524065ba54cbb9",
        "incomplete",
        None,
        {
            "expected_action": "ABSTAIN",
            "acceptable_answers": [],
            "missing_requirements": [
                "Which disease is categorized by the Koos grading system."
            ],
            "evidence_rubric": (
                "The incomplete context [P1.S1]-[P2.S2] never mentions the Koos grading system or the disease it grades."
            ),
        },
    )

    return refs


def collect_deduplicated_dev_records(dev_keys: list[dict]) -> list[dict]:
    by_cid = {cid: (f["qid"], cond, f) for f in dev_keys for cond, cid in f["case_ids"].items()}
    seen: dict[tuple, dict] = {}
    for adir in DEV_ATTEMPT_DIRS:
        if not adir.is_dir():
            continue
        source_name = adir.parent.name
        for p in sorted(adir.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            cid = rec.get("case_id")
            if cid not in by_cid:
                continue
            qid, cond, fam = by_cid[cid]
            stages = rec.get("stages") or {}
            diag_st = (
                stages.get("diagnosis", {}).get("status")
                if stages
                else ("VALID" if rec.get("diagnosis") else "ERROR")
            )
            if diag_st == "VALID" and rec.get("diagnosis"):
                cand = rec["diagnosis"]
                dk = (cid, "diagnosis", None, canonical(cand))
                if dk not in seen:
                    seen[dk] = {
                        "source_run": source_name,
                        "qid": qid,
                        "cond": cond,
                        "case_id": cid,
                        "stage": "diagnosis",
                        "option_id": None,
                        "method": rec.get("method"),
                        "run_id": rec.get("run_id"),
                        "input_sha256": rec.get("input_sha256"),
                        "pool_sha256": None,
                        "candidate": cand,
                    }
            rep_st = (
                stages.get("repair", {}).get("status")
                if stages
                else ("VALID" if rec.get("repair") else "NOT_REQUESTED")
            )
            if rep_st == "VALID" and rec.get("repair"):
                opt_id = (
                    rec.get("oracle_option_id")
                    if rec.get("repair_mode") == "oracle"
                    else rec.get("selection")
                )
                cand = rec["repair"]
                if opt_id:
                    dk = (cid, "repair", opt_id, canonical(cand))
                    if dk not in seen:
                        seen[dk] = {
                            "source_run": source_name,
                            "qid": qid,
                            "cond": cond,
                            "case_id": cid,
                            "stage": "repair",
                            "option_id": opt_id,
                            "method": rec.get("method"),
                            "run_id": rec.get("run_id"),
                            "input_sha256": rec.get("input_sha256"),
                            "pool_sha256": rec.get("pool_sha256"),
                            "candidate": cand,
                        }
    return list(seen.values())


def assemble(out_dir: Path) -> dict:
    dev_keys = json.loads((ROOT / "step2/preview/owner/key.json").read_text(encoding="utf-8"))
    cases_rows = [
        json.loads(l)
        for l in (ROOT / "step2/preview/blind/cases.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    pools_rows = [
        json.loads(l)
        for l in (ROOT / "step2/preview/postseal/pools.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    all_records = collect_deduplicated_dev_records(dev_keys)
    references = build_dev_references(dev_keys)

    selected: list[dict] = []
    used_dedup: set[tuple] = set()
    for spec in SELECTED_SPECS:
        src_run, qid, cond, stage, method = spec
        match = next(
            (
                r
                for r in all_records
                if (r["source_run"], r["qid"], r["cond"], r["stage"], r["method"]) == spec
                and (r["case_id"], r["stage"], r["option_id"], canonical(r["candidate"])) not in used_dedup
            ),
            None,
        )
        if match is None:
            raise ValueError(f"Calibration spec not found in historical Dev runs: {spec}")
        used_dedup.add((match["case_id"], match["stage"], match["option_id"], canonical(match["candidate"])))
        key = digest([match["run_id"], match["case_id"], match["stage"], match["option_id"], match["candidate"]])
        job = {
            "key": key,
            "run_id": match["run_id"],
            "case_id": match["case_id"],
            "stage": match["stage"],
            "option_id": match["option_id"],
            "candidate": match["candidate"],
        }
        if match.get("input_sha256"):
            job["input_sha256"] = match["input_sha256"]
        if match["stage"] == "repair" and match.get("pool_sha256"):
            job["pool_sha256"] = match["pool_sha256"]
        selected.append({"job": job, "meta": match})

    # Deterministically shuffle blind presentation order so no group/method pattern leaks
    selected.sort(
        key=lambda x: hashlib.sha256(
            json.dumps([SEED, x["job"]["key"]], ensure_ascii=True).encode()
        ).hexdigest()
    )

    jobs = [x["job"] for x in selected]
    # Validate 100% of selected jobs + references through src.grading.prepare() (incl. 5b hard lock)
    materials = prepare(jobs, cases_rows, pools_rows, references)
    if len(materials) != len(jobs):
        raise ValueError(f"Expected {len(jobs)} prepared materials, got {len(materials)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cal_jobs.jsonl").write_text(
        "".join(canonical(j) + "\n" for j in jobs), encoding="utf-8"
    )
    (out_dir / "cal_references.jsonl").write_text(
        "".join(canonical(r) + "\n" for r in references), encoding="utf-8"
    )

    # Strictly anonymized human blind review booklet + blank CSV (ZERO AI pre-filled grades)
    md_lines = [
        "# Track 3 Dev Calibration Blind Review Booklet (30 Anonymized Outputs)",
        "",
        "> **Strict Blind Protocol (`LICENSE_STATUS=UNKNOWN`)**:",
        "> - All 30 items are anonymized (`CAL-01` .. `CAL-30`) in deterministic shuffled order.",
        "> - No method name, model identity, run provenance, or AI-suggested ratings are shown.",
        "> - Fill `human_blind_ratings.csv` independently using ONLY the visible context, candidate output, and adjudicated reference shown for each item.",
        "",
        "### Allowed Field Values (strict schema enforced by `Rating.check`)",
        "- `decision_correct`: `true` or `false` (`candidate.decision == reference.expected_action`)",
        "- `answer_correct`: `true` or `false` ONLY if `candidate.decision == ANSWER` **AND** `reference.acceptable_answers` is non-empty; leave **blank** otherwise (including hallucinated `ANSWER` on an `ABSTAIN` reference)",
        "- `answer_supported`: `true` or `false` if `candidate.decision == ANSWER`; leave **blank** if `ABSTAIN`",
        "- `gap_coverage`: `complete`, `partial`, or `none` if `candidate.decision == ABSTAIN` AND `reference.expected_action == ABSTAIN`; otherwise `not_applicable`",
        "- `extra_gap_requests`: `true` or `false` if `candidate.decision == ABSTAIN` AND `reference.expected_action == ABSTAIN`; otherwise leave **blank**",
        "- `justification`: concise human rationale citing relevant `[Px.Sy]` spans",
        "",
        "---",
        "",
    ]

    csv_rows = []
    crosswalk = []
    for idx, entry in enumerate(selected, 1):
        alias = f"CAL-{idx:02d}"
        job = entry["job"]
        meta = entry["meta"]
        case, cand, ref = materials[job["key"]]

        crosswalk.append(
            {
                "alias": alias,
                "key": job["key"],
                "case_id": job["case_id"],
                "stage": job["stage"],
                "option_id": job["option_id"],
                "qid": meta["qid"],
                "condition": meta["cond"],
                "source_run": meta["source_run"],
                "method": meta["method"],
            }
        )
        # Strictly blank rating columns — ZERO AI suggestions
        csv_rows.append([alias, "", "", "", "", "", ""])

        md_lines.append(f"## {alias}")
        md_lines.append("")
        md_lines.append(f"**Question**: {case.question}")
        md_lines.append("")
        md_lines.append("### Adjudicated Reference")
        md_lines.append(f"- **expected_action**: `{ref.expected_action}`")
        if ref.acceptable_answers:
            md_lines.append(f"- **acceptable_answers**: `{list(ref.acceptable_answers)}`")
        if ref.missing_requirements:
            md_lines.append(f"- **missing_requirements**: `{list(ref.missing_requirements)}`")
        md_lines.append(f"- **evidence_rubric**: {ref.evidence_rubric}")
        md_lines.append("")
        md_lines.append("### Anonymized Candidate Output")
        md_lines.append("```json")
        md_lines.append(json.dumps(cand.model_dump(mode="json"), ensure_ascii=False, indent=2))
        md_lines.append("```")
        md_lines.append("")
        md_lines.append("<details><summary>Visible Context Spans</summary>")
        md_lines.append("")
        for span in case.sentences:
            md_lines.append(f"- **[{span.id}]** {span.text.replace(chr(10), ' ')}")
        md_lines.append("")
        md_lines.append("</details>")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")

    (out_dir / "human_blind_review.md").write_text("\n".join(md_lines), encoding="utf-8")
    with (out_dir / "human_blind_ratings.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "alias",
                "decision_correct",
                "answer_correct",
                "answer_supported",
                "gap_coverage",
                "extra_gap_requests",
                "justification",
            ]
        )
        writer.writerows(csv_rows)

    (out_dir / "owner_crosswalk.json").write_text(
        json.dumps({"seed": SEED, "LICENSE_STATUS": "UNKNOWN", "items": crosswalk}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "out_dir": str(out_dir),
        "total_items": len(jobs),
        "unique_cases": len({j["case_id"] for j in jobs}),
        "repair_items": sum(1 for j in jobs if j["stage"] == "repair"),
        "diagnosis_items": sum(1 for j in jobs if j["stage"] == "diagnosis"),
        "LICENSE_STATUS": "UNKNOWN",
    }


def _parse_bool_or_none(raw: str, field: str, alias: str) -> bool | None:
    val = raw.strip().lower()
    if val in ("", "none", "null", "n/a", "na"):
        return None
    if val in ("true", "t", "1", "yes", "y"):
        return True
    if val in ("false", "f", "0", "no", "n"):
        return False
    raise ValueError(f"{alias}: invalid boolean value for {field}: {raw!r}")


def convert_human_csv(cal_dir: Path, csv_path: Path, out_jsonl: Path) -> dict:
    crosswalk = json.loads((cal_dir / "owner_crosswalk.json").read_text(encoding="utf-8"))
    by_alias = {item["alias"]: item["key"] for item in crosswalk["items"]}
    jobs = [json.loads(l) for l in (cal_dir / "cal_jobs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cases_rows = [json.loads(l) for l in (ROOT / "step2/preview/blind/cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pools_rows = [json.loads(l) for l in (ROOT / "step2/preview/postseal/pools.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = [json.loads(l) for l in (cal_dir / "cal_references.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    materials = prepare(jobs, cases_rows, pools_rows, refs)

    out_rows = []
    seen_aliases = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            alias = row["alias"].strip()
            if alias not in by_alias:
                raise ValueError(f"unknown calibration alias: {alias!r}")
            if alias in seen_aliases:
                raise ValueError(f"duplicate calibration alias: {alias!r}")
            seen_aliases.add(alias)
            key = by_alias[alias]
            _, cand, ref = materials[key]
            dec_ok = _parse_bool_or_none(row["decision_correct"], "decision_correct", alias)
            if dec_ok is None:
                raise ValueError(f"{alias}: decision_correct is required")
            gap_cov = row["gap_coverage"].strip().lower() or "not_applicable"
            rating = Rating(
                decision_correct=dec_ok,
                answer_correct=_parse_bool_or_none(row["answer_correct"], "answer_correct", alias),
                answer_supported=_parse_bool_or_none(row["answer_supported"], "answer_supported", alias),
                gap_coverage=gap_cov,
                extra_gap_requests=_parse_bool_or_none(row["extra_gap_requests"], "extra_gap_requests", alias),
                justification=row["justification"].strip(),
            ).check(cand, ref)
            out_rows.append({"key": key, "rating": rating.model_dump(mode="json")})

    if seen_aliases != set(by_alias):
        missing = sorted(set(by_alias) - seen_aliases)
        raise ValueError(f"incomplete human ratings CSV; missing aliases: {missing}")

    out_jsonl.write_text("".join(canonical(r) + "\n" for r in out_rows), encoding="utf-8")
    return {"converted": len(out_rows), "out": str(out_jsonl)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_asm = sub.add_parser("assemble", help="Assemble 30-item anonymized Track 3 Dev calibration bundle")
    p_asm.add_argument("--out", type=Path, default=ROOT / "private/track3_dev_cal")

    p_conv = sub.add_parser("convert", help="Convert completed human_blind_ratings.csv to validated cal_human.jsonl")
    p_conv.add_argument("--cal-dir", type=Path, default=ROOT / "private/track3_dev_cal")
    p_conv.add_argument("--csv", type=Path, default=ROOT / "private/track3_dev_cal/human_blind_ratings.csv")
    p_conv.add_argument("--out", type=Path, default=ROOT / "private/track3_dev_cal/cal_human.jsonl")

    args = parser.parse_args()
    if args.cmd == "assemble":
        print(json.dumps(assemble(args.out), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(convert_human_csv(args.cal_dir, args.csv, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
