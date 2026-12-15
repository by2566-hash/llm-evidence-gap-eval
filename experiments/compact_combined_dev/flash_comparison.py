"""Run the registered three-arm Dev experiment with DeepSeek Flash and pair it with V4-Pro."""
import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import socket

import study
from scoring import ARMS, aggregate, blind_reviews, development_decision, matches, paired_interval, score_reviews

PRO_PROTOCOL = "c259e603000ff30fb86cda9861fe55638bd8b701037847b6bc38bb440eb1d7dd"
FLASH = replace(study.CFG, model="deepseek-flash", release_tag="DeepSeek-V4.1-Flash-1017")


@contextmanager
def flash_configuration():
    # The parent study is frozen. Only this isolated process selects another model.
    original = study.CFG, study.PRICES, study.CEILING
    inp, output, _ = study.MODEL_PRICING[FLASH.model]
    study.CFG = FLASH
    study.PRICES = {FLASH.model: (inp, output, study.BOUND)}
    study.CEILING = inp * study.BOUND + output * FLASH.max_tokens
    try:
        yield
    finally:
        study.CFG, study.PRICES, study.CEILING = original


def load_rows(folder, items, key):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["protocol"] != key:
        raise ValueError("Wrong result protocol")
    rows = {}
    for arm in ARMS:
        for it in items:
            cid = it.case.case_id
            row = json.loads((folder / arm / cid / "result.json").read_text())
            if (row["arm"], row["case_id"]) != (arm, cid):
                raise ValueError("Result does not match the expected arm and input")
            rows[arm, cid] = row
    if aggregate(items, rows)["arms"] != summary["arms"]:
        raise ValueError("Aggregated source rows differ from the reported counts")
    return rows


def by_family(items, rows, arm):
    cells = {}
    for it in items:
        row = rows[arm, it.case.case_id]
        cell = cells.setdefault(it.family, dict(decision=0, cited_answer=0, selected_then_cited_answer=0,
                                               missing_diagnosis=0, workflow_tokens=0))
        diagnosis = row.get("diagnosis")
        action = "ANSWER" if it.proofs else "ABSTAIN"
        cell["decision"] += bool(diagnosis and diagnosis["decision"] == action)
        cell["missing_diagnosis"] += diagnosis is None
        cell["cited_answer"] += matches(it, diagnosis)
        cell["workflow_tokens"] += sum(u["prompt_tokens"] + u["completion_tokens"] for u in row["usage"].values())
        if it.condition == "incomplete" and row.get("selection") == it.positive:
            repaired = next(i for i in items if i.family == it.family and i.condition == "repair-correct")
            cell["selected_then_cited_answer"] += matches(repaired, row.get("repair"))
    return cells


def compare(items, pro, flash):
    # Contrast of contrasts on the same families. Use all planned items, including failures.
    p = {a: by_family(items, pro, a) for a in ARMS}
    f = {a: by_family(items, flash, a) for a in ARMS}
    results = {}
    for baseline in ("structured", "combined"):
        metrics = {}
        for metric, denom in (("decision", 4), ("cited_answer", 2), ("selected_then_cited_answer", 1),
                              ("missing_diagnosis", 4), ("workflow_tokens", 4)):
            diffs = []
            for arm_data in (p, f):
                diffs.append([(cell[metric] - arm_data[baseline][i][metric])/denom
                              for i, cell in sorted(arm_data["compact"].items())])
            metrics[metric] = {
                "pro_gap": sum(diffs[0])/len(diffs[0]), "flash_gap": sum(diffs[1])/len(diffs[1]),
                "flash_gap_minus_pro_gap": paired_interval([b-a for a,b in zip(*diffs, strict=True)])}
        results["compact_minus_" + baseline] = metrics
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--report", action="store_true", help="Recompute contrasts from the completed runs")
    mode.add_argument("--ratings", type=Path, help="Score the independent Flash blind review return")
    parser.add_argument("--max-usd", type=Decimal)
    args = parser.parse_args()
    if args.live != (args.max_usd is not None) or (args.live and
            (not args.max_usd.is_finite() or args.max_usd <= 0)):
        parser.error("--live and a finite positive --max-usd must be used together")
    items = study.panel()
    study.panel_checks(items)
    if (study.identity(items) != PRO_PROTOCOL or
            (study.HERE / "protocol.sha256").read_text().strip() != PRO_PROTOCOL):
        raise SystemExit("Original Pro protocol differs")
    pro_dir = study.ROOT / "runs" / "compact_combined_dev" / PRO_PROTOCOL
    pro = load_rows(pro_dir, items, PRO_PROTOCOL)
    with flash_configuration():
        key = study.digest([PRO_PROTOCOL, study.identity(items), hashlib.sha256(Path(__file__).read_bytes()).hexdigest()])
        out = study.ROOT / "runs" / "compact_combined_flash_dev" / key
        result = {"model": FLASH.model, "release": FLASH.release_tag, "thinking": FLASH.thinking,
                  "protocol": key, "pro_protocol": PRO_PROTOCOL, "cases": len(items),
                  "matched_pro_diagnosis_records": len(pro), "arms": ARMS}
        if args.live:
            study.load_dotenv(study.ROOT / ".env")
            if not os.environ.get(FLASH.key_env):
                raise SystemExit("Missing DeepSeek API key")
            try:
                socket.getaddrinfo("api.deepseek.com", 443, type=socket.SOCK_STREAM)
            except socket.gaierror as exc:
                raise SystemExit("Cannot resolve api.deepseek.com; no Flash requests started.") from exc
            asyncio.run(study.execute(items, key, out, args.max_usd, study.HTTPTransport()))
        if args.live or args.report or args.ratings:
            if not (out / "summary.json").is_file():
                raise SystemExit("Flash study has no completed summary")
            flash = load_rows(out, items, key)
            summary = json.loads((out / "summary.json").read_text())
            result.update(flash=summary, paired_model_comparison=compare(items, pro, flash))
            if args.ratings:
                jobs, mapping = blind_reviews(items, flash, key)
                semantic = score_reviews(items, flash, jobs, mapping, args.ratings)
                semantic["development_decision"] = development_decision(semantic, summary["arms"])
                result["semantic"] = semantic
                ratings_hash = hashlib.sha256(args.ratings.read_bytes()).hexdigest()
                study.write(out / ("scored_" + ratings_hash + ".json"), json.dumps(semantic, indent=2))
            if args.live:
                study.write(out / "model_comparison.json", json.dumps(result, indent=2))
        else:
            result["live_calls"] = 0
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
