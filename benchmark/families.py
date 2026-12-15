"""Original family constructor and leakage gates, without private selection lists."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from . import surface as bp
from src.contracts import BlindCase, Pool
from src.evaluation import connected_groups
from src.spans import segment

SEED = "nlp1011-stage2-test-probes-20261203-v1"

TWOWIKI_SPAN_CAP = 28
MUSIQUE_SPAN_CAP = 55
PROBE_SPAN_CAP = 32
COLLECTION_MEAN_CAP = 0.50
SHORTCUT_METRICS = (
    "overlap",
    "jaccard",
    "least_overlap",
    "least_jaccard",
    "shortest",
    "longest",
    "title_match",
)

def opaque(*values):
    raw = json.dumps([SEED, *values], ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:18]


def word_hit(needle: str, haystack: str) -> bool:
    needle = needle.strip()
    if not needle:
        return False
    pattern = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
    return bool(re.search(pattern, haystack, flags=re.IGNORECASE))


def build_pool(
    sources: list[dict],
    dest: Path,
    split: str,
    shortfall: dict | None = None,
) -> list[dict]:
    """Build blind/cases.jsonl, postseal/pools.jsonl, owner/key.json, owner/shortcut_audit.json."""
    private: list[dict] = []
    cases: list[dict] = []
    tasks: list[dict] = []

    positions = {
        f["id"]: n % 4
        for n, f in enumerate(sorted(sources, key=lambda f: opaque("slot", f["id"])))
    }

    for f in sources:
        units, positive = f["units"], f["pos"]
        if split == "probes" or f.get("full_doc_probe"):
            # Standalone untouched full-doc mechanism probe: ZERO negative units removed.
            all_units = [i for i in range(len(units)) if units[i]]
            inc_units = [i for i in all_units if i != positive]
            vis = "\n".join(units[i] for i in inc_units)
            if not inc_units or units[positive] in vis:
                raise ValueError(f"invalid full-doc probe base for {f['id']}")
            contexts = {
                "complete": all_units,
                "incomplete": inc_units,
            }
            cap = f.get("span_cap")
            ids = {}
            span_counts = {}
            for cond, indices_context in contexts.items():
                spans = []
                for p, i in enumerate(indices_context, 1):
                    for s, t in enumerate(segment(units[i]), 1):
                        spans.append({"id": f"P{p}.S{s}", "text": t})
                if cap is not None and len(spans) > cap:
                    raise ValueError(
                        f"span cap exceeded for {f['id']} ({cond}): {len(spans)} > {cap}"
                    )
                span_counts[cond] = len(spans)
                key = opaque("case", split, f["id"], cond, f["question"], spans)
                ids[cond] = key
                case_obj = {"case_id": key, "question": f["question"], "sentences": spans}
                BlindCase.model_validate(case_obj)
                cases.append(case_obj)

            entry = {
                "source": f["source"],
                "qid": f["id"],
                "case_ids": ids,
                "target_unit": positive,
                "full_doc_units": all_units,
                "incomplete_units": inc_units,
                "omitted_negative_units": [],
                "span_counts": span_counts,
                "answer": f["answer"],
                "answer_aliases": f.get("answer_aliases", []),
                "deleted_facts": f.get("deleted_facts", []),
                "gap": f["gap"],
                "group_keys": bp.split_keys(f),
                "approval": "stage2_curated",
                "owner_disposition": "独立机制探针（天然全文，不入A/B四选一盲审）",
                "owner_note": "Untouched full-document ConditionalQA mechanism probe (<= 32 spans).",
                "intended_use": ["walker_revision_probe"],
                "mode": "full_doc_mechanism_probe",
                "flags": [],
                "LICENSE_STATUS": "UNKNOWN",
                "split": split,
                "should_preserve_tree": bool(f.get("should_preserve_tree", False)),
                "allowed_mutable_nodes": list(f.get("allowed_mutable_nodes", [])),
                "expected_decisions": dict(
                    f.get(
                        "expected_decisions",
                        {"complete": "ANSWER", "incomplete": "ABSTAIN"},
                    )
                ),
            }
            private.append(entry)
            continue

        sentence_pool = f.get("sentence_pool")
        if sentence_pool:
            neg = list(sentence_pool["negatives"])
        elif f.get("fixed_negatives"):
            neg = list(f["fixed_negatives"])
        else:
            neg = bp.choose_negatives(f)
        indices = neg.copy()
        indices.insert(positions[f["id"]], positive)
        omitted = set(indices)
        if sentence_pool:
            omitted.update(sentence_pool.get("skip", []))
        base = [i for i in range(len(units)) if i not in omitted and units[i]]
        vis = "\n".join(units[i] for i in base)
        if not base or any(units[j] in vis for j in indices):
            raise ValueError(
                f"empty base or repeated candidate in visible evidence for {f['id']}"
            )
        base_titles = {
            units[i].split("\n", 1)[0].strip().casefold()
            for i in base
            if "\n" in units[i]
        }
        dup_opt_titles = [
            units[j].split("\n", 1)[0].strip()
            for j in indices
            if "\n" in units[j]
            and units[j].split("\n", 1)[0].strip().casefold() in base_titles
        ]
        if dup_opt_titles:
            raise ValueError(
                f"option title duplicates visible base paragraph for {f['id']}: {dup_opt_titles}"
            )

        options = [
            {"id": opaque("opt", f["id"], i, units[i]), "text": units[i]}
            for i in indices
        ]
        # Deterministically permute repair-correct and repair-ineffective unit order so
        # variants do not share a mechanical P1..Pk prefix + appended tail cue with incomplete.
        rc_order = sorted(
            [*base, positive],
            key=lambda i: opaque("variant-order", f["id"], "repair-correct", i),
        )
        ri_order = sorted(
            [*base, neg[0]],
            key=lambda i: opaque("variant-order", f["id"], "repair-ineffective", i),
        )
        contexts = {
            "complete": sorted([*base, positive]),
            "incomplete": base,
            "repair-correct": rc_order,
            "repair-ineffective": ri_order,
        }

        cap = f.get("span_cap")
        ids = {}
        span_counts = {}
        for cond, indices_context in contexts.items():
            spans = []
            for p, i in enumerate(indices_context, 1):
                for s, t in enumerate(segment(units[i]), 1):
                    spans.append({"id": f"P{p}.S{s}", "text": t})
            if cap is not None and cond in {"complete", "incomplete"} and len(spans) > cap:
                raise ValueError(
                    f"span cap exceeded for {f['id']} ({cond}): {len(spans)} > {cap}"
                )
            span_counts[cond] = len(spans)
            key = opaque("case", split, f["id"], cond, f["question"], spans)
            ids[cond] = key
            case_obj = {"case_id": key, "question": f["question"], "sentences": spans}
            BlindCase.model_validate(case_obj)
            cases.append(case_obj)

        pool_obj = {"case_id": ids["incomplete"], "options": options}
        Pool.model_validate(pool_obj)
        tasks.append(pool_obj)

        k = indices.index(positive)
        sc = bp.scores(f["question"], [x["text"] for x in options], k, vis)
        if any(sc[m] >= 1.0 for m in SHORTCUT_METRICS):
            raise ValueError(f"per-item surface shortcut gate failed for {f['id']}: {sc}")

        flags: list[str] = []

        entry = {
            "source": f["source"],
            "qid": f["id"],
            "case_ids": ids,
            "positive": options[k]["id"],
            "position": k + 1,
            "target_unit": positive,
            "negative_units": neg,
            "option_units": indices,
            "common_units": base,
            "ineffective": options[indices.index(neg[0])]["id"],
            "option_sources": [
                sentence_pool["windows"][str(i)]
                if sentence_pool
                else {"record": f["id"], "unit_index": i}
                for i in indices
            ],
            "scores": sc,
            "span_counts": span_counts,
            "answer": f["answer"],
            "answer_aliases": f.get("answer_aliases", []),
            "deleted_facts": f.get("deleted_facts", []),
            "gap": f["gap"],
            "group_keys": bp.split_keys(f),
            "approval": "stage2_curated",
            "owner_disposition": "保留复核",
            "owner_note": f"Stage 2 deterministic curation ({split}).",
            "intended_use": (
                ["walker_revision_probe"]
                if split == "probes"
                else ["gap_id", "selection", "recovery"]
            ),
            "flags": flags,
            "LICENSE_STATUS": "UNKNOWN",
            "split": split,
        }
        entry["bridge_terms"] = bridge_terms(f)
        if "context_sha256" in f:
            entry["context_sha256"] = f["context_sha256"]
        if "should_preserve_tree" in f:
            entry["should_preserve_tree"] = bool(f["should_preserve_tree"])
        if "allowed_mutable_nodes" in f:
            entry["allowed_mutable_nodes"] = list(f["allowed_mutable_nodes"])
        private.append(entry)

    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("case ID collision")

    if split == "test" and private:
        verify_cross_item_leakage(private, cases, tasks)
        for metric in ("overlap", "jaccard", "least_overlap", "least_jaccard"):
            mean_val = sum(f["scores"][metric] for f in private) / len(private)
            if mean_val > COLLECTION_MEAN_CAP:
                raise ValueError(
                    f"collection gate failed: mean({metric})={mean_val:.4f} > {COLLECTION_MEAN_CAP}"
                )

    bp.rows(dest / "blind/cases.jsonl", sorted(cases, key=lambda c: c["case_id"]))
    bp.rows(dest / "postseal/pools.jsonl", sorted(tasks, key=lambda t: t["case_id"]))
    bp.save(dest / "owner/key.json", private)

    mean_scores = (
        {
            k: sum(f["scores"][k] for f in private) / len(private)
            for k in private[0]["scores"]
        }
        if private and "scores" in private[0]
        else {}
    )
    audit = {
        "split": split,
        "n": len(private),
        "chance": 0.25 if mean_scores else None,
        "tie": "uniform at tied maximum" if mean_scores else "not_applicable (full-doc mechanism probe)",
        "position": (
            sorted(Counter(f["position"] for f in private).items())
            if private and "position" in private[0]
            else []
        ),
        "mean": mean_scores,
        "source_counts": dict(sorted(Counter(f["source"] for f in private).items())),
        "LICENSE_STATUS": "UNKNOWN",
        "shortfall": shortfall or {},
    }
    bp.save(dest / "owner/shortcut_audit.json", audit)
    return private


def bridge_terms(family: dict) -> list[str]:
    steps = family.get("dependencies", [])
    if steps and isinstance(steps[0], dict):
        return [step["answer"] for step in steps[:-1]]
    subjects = {str(subject).strip().casefold() for subject, _, _ in steps}
    return [obj for _, _, obj in steps if str(obj).strip().casefold() in subjects]


def verify_cross_item_leakage(keys: list[dict], cases: list[dict], pools: list[dict]) -> None:
    """Check every directed pair across first-pass and follow-up reviewer text."""
    by_case = {case["case_id"]: case for case in cases}
    by_pool = {pool["case_id"]: pool for pool in pools}
    visible = {}
    for family in keys:
        cid = family["case_ids"]["incomplete"]
        texts = [option["text"] for option in by_pool[cid]["options"]]
        for variant_id in family["case_ids"].values():
            case = by_case[variant_id]
            texts.append(case["question"])
            texts.extend(span["text"] for span in case["sentences"])
        visible[family["qid"]] = "\n".join(dict.fromkeys(texts))
    hits = []
    for family in keys:
        terms = dict.fromkeys([family["answer"], *family.get("answer_aliases", []),
                               *family.get("bridge_terms", []), *family.get("deleted_facts", [])])
        for qid, text in visible.items():
            if qid != family["qid"]:
                for term in terms:
                    if word_hit(term, text):
                        hits.append((family["qid"], qid, term))
    if hits:
        raise ValueError(f"cross-item leakage: {hits}")
    if any("bridge_terms" not in f for f in keys):
        raise ValueError("cannot certify cross-item isolation without frozen bridge terms")


def verify_cross_split_disjointness(
    dev_keys: list[dict], test_keys: list[dict], probe_keys: list[dict]
) -> dict[str, str]:
    combined = [*dev_keys, *test_keys, *probe_keys]
    groups = connected_groups(combined)
    dev_g = {groups[f["qid"]] for f in dev_keys}
    test_g = {groups[f["qid"]] for f in test_keys}
    probe_g = {groups[f["qid"]] for f in probe_keys}
    if dev_g & test_g:
        raise ValueError(f"dev/test group overlap: {dev_g & test_g}")
    if dev_g & probe_g:
        raise ValueError(f"dev/probes group overlap: {dev_g & probe_g}")
    if test_g & probe_g:
        raise ValueError(f"test/probes group overlap: {test_g & probe_g}")

    all_case_ids = [
        cid for f in combined for cid in f["case_ids"].values()
    ]
    if len(set(all_case_ids)) != len(all_case_ids):
        raise ValueError("case_id collision across dev + test + probes")
    return groups
