"""Replay logged diagnosis policies. Standard library only, no network or model access."""
import csv
import hashlib
import json
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ARCHIVE = ROOT / "runs/track2_seal_20261210/track2_prejudge_20261210.zip"
ARCHIVE_SHA = "9a7854530999fe4459a565042cad201f4877ba88ed609a42db7abbcffbe94e20"
ARM = "runs/frozen_test_v4pro/arms/main_with_gap/"
METHODS = ("structured", "identify_verify", "certify_fixed")


def lines(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def meta(families):
    return {cid: (f["qid"], condition) for f in families
            for condition, cid in f["case_ids"].items()}


def references(raw):
    return {r["case_id"]: r["reference"]["expected_action"] for r in lines(raw)
            if r["option_id"] is None}


def first_attempts(records, duplicates_allowed):
    selected = {}
    for r in sorted(records, key=lambda x: x["started_at_ns"]):
        if r["method"] not in METHODS or r["repair_mode"] != "none":
            continue
        key = (r["case_id"], r["method"])
        if key in selected and not duplicates_allowed:
            raise ValueError(f"Unexpected duplicate: {key}")
        selected.setdefault(key, r)
    return selected


def frozen():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    with zipfile.ZipFile(ARCHIVE) as z:
        hashes = {p: hashlib.sha256(z.read(p)).hexdigest() for p in
                  ("src/pipeline.py", "src/closure.py", "src/contracts.py", "src/storage.py")}
        assert all(hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == v for k, v in hashes.items())
        keys = meta(json.loads(z.read("step2/preview_test/owner/key.json")))
        refs = references(z.read("private/test_review_20261208/references.jsonl"))
        attempts = first_attempts([json.loads(z.read(n)) for n in z.namelist()
                                   if n.startswith(ARM + "attempts/") and n.endswith(".json")], False)
        stages = lines(z.read(ARM + "stage2_reader.jsonl"))
        snapshots = {s["key"]: s["data"]["draft"] for s in stages if "draft" in s["data"]}
        drafts = {cid: snapshots[r["run_id"]] for (cid, m), r in attempts.items() if m == "identify_verify"}
    assert len(keys) == len(refs) == len(drafts) == 48
    return keys, refs, attempts, drafts, {"archive_sha256": ARCHIVE_SHA, "source_sha256": hashes}


def flash_dev():
    base = ROOT / "runs/dev_full/v3"
    paths = sorted((base / "attempts").glob("*.json"))
    records = [json.loads(p.read_bytes()) for p in paths]
    attempts = first_attempts(records, True)
    key_file = ROOT / "step2/preview/owner/key.json"
    ref_file = ROOT / "private/track3_dev_cal/cal_references.jsonl"
    keys = meta(json.loads(key_file.read_bytes()))
    refs = references(ref_file.read_bytes())
    db = sqlite3.connect((base / "cache.db").resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    drafts = {}
    try:
        for (cid, method), r in attempts.items():
            if method != "identify_verify":
                continue
            stages = [c["stage"] for c in r["calls"]]
            if stages == ["identify"]:
                assert r["status"] == "ERROR"
                drafts[cid] = None
            else:
                assert stages == ["identify", "verify"]
                first = r["calls"][0]
                cached = db.execute("select reply from cache where key=?", (first["key"],)).fetchone()
                drafts[cid] = json.loads(json.loads(cached[0])["text"])
    finally:
        db.close()
    return keys, refs, attempts, drafts, {
        "directory": "runs/dev_full/v3", "attempt_selection": "earliest started_at_ns per case and method",
        "selected_attempts_sha256": hashlib.sha256(json.dumps(attempts_as_list(attempts), sort_keys=True).encode()).hexdigest(),
        "reference_sha256": hashlib.sha256(ref_file.read_bytes()).hexdigest(),
        "family_key_sha256": hashlib.sha256(key_file.read_bytes()).hexdigest(),
    }


def attempts_as_list(attempts):
    return [attempts[k] for k in sorted(attempts)]


def action(diagnosis):
    return diagnosis["decision"] if diagnosis else "ERROR"


def result(record):
    return record.get("diagnosis") if record["status"] == "VALID" else None


def selector_gap(diagnosis):
    if diagnosis is None or diagnosis["decision"] == "ANSWER":
        return None
    if diagnosis.get("gap_detail") is not None:
        return diagnosis["gap_detail"]
    return {"gaps": diagnosis["gaps"], "explanation": diagnosis["explanation"]}


def replay(dataset, source):
    keys, refs, attempts, drafts, provenance = source
    records, pairs = [], []
    for cid in sorted(drafts):
        family, condition = keys[cid]
        s, iv, c = [attempts[cid, m] for m in METHODS]
        assert len({v["input_sha256"] for v in (s, iv, c)}) == 1
        assert len({v["profile"] for v in (s, iv, c)}) == 1
        d, v, sf = drafts[cid], result(iv), result(s)
        calls = iv["calls"]
        assert calls[0]["stage"] == "identify"
        if d:
            assert [x["stage"] for x in calls] == ["identify", "verify"]
        expected = refs.get(cid, "")
        policies = {
            "structured": (sf, s["calls"]),
            "certify_fixed": (result(c), c["calls"]),
            "identify_only": (d, calls[:1]),
            "identify_verify": (v, calls),
        }
        for trigger in ("ANSWER", "ABSTAIN"):
            check = action(d) == trigger
            policies["verify_if_" + trigger] = (v if check else d, calls if check else calls[:1])
        # Cold independent second drafts see exactly their ordinary question and context.
        # On trigger use the whole second output, including an execution error.
        s_trigger = action(sf) == "ANSWER"
        policies["structured_answer_to_identify"] = (d if s_trigger else sf,
                                                     s["calls"] + (calls[:1] if s_trigger else []))
        i_trigger = action(d) == "ABSTAIN"
        policies["identify_abstain_to_structured"] = (sf if i_trigger else d,
                                                     calls[:1] + (s["calls"] if i_trigger else []))
        for policy, (diag, used) in policies.items():
            assert all(x.get("usage", {}).get("total_tokens") is not None for x in used)
            records.append(dict(dataset=dataset, family=family, case=cid, condition=condition,
                                expected=expected, policy=policy, action=action(diag), calls=len(used),
                                tokens=sum(x["usage"]["total_tokens"] for x in used),
                                cache_hits=sum(bool(x["cached"]) for x in used),
                                uncached_tokens=sum(x["usage"]["total_tokens"] for x in used if not x["cached"])))
        changed = [k for k in sorted(set(d) | set(v)) if d.get(k) != v.get(k)] if d and v else []
        pairs.append(dict(dataset=dataset, family=family, case=cid, condition=condition, expected=expected,
                          identify=action(d), verify=action(v), structured=action(sf), certify=action(result(c)),
                          fields_changed="|".join(changed), identify_attempt=iv["attempt"],
                          skip_verify_same_selector_gap=(selector_gap(d) == selector_gap(v)) if d and v else "",
                          input_sha256=s["input_sha256"]))
    return records, pairs, provenance


def stat(rows):
    expected = [r for r in rows if r["expected"]]
    return dict(planned=len(rows), referenced=len(expected), families=len({r["family"] for r in rows}),
                answerable=sum(r["expected"] == "ANSWER" for r in expected),
                insufficient=sum(r["expected"] == "ABSTAIN" for r in expected),
                answers_on_answerable=sum(r["expected"] == r["action"] == "ANSWER" for r in expected),
                answers_on_insufficient=sum(r["expected"] == "ABSTAIN" and r["action"] == "ANSWER" for r in expected),
                errors_all=sum(r["action"] == "ERROR" for r in rows),
                errors_referenced=sum(r["action"] == "ERROR" for r in expected),
                decisions_correct=sum(r["action"] == r["expected"] for r in expected),
                calls=sum(r["calls"] for r in rows), tokens=sum(r["tokens"] for r in rows),
                cache_hits=sum(r["cache_hits"] for r in rows),
                calls_excluding_local_cache=sum(r["calls"] - r["cache_hits"] for r in rows),
                tokens_excluding_local_cache=sum(r["uncached_tokens"] for r in rows))


def save_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    all_records, all_pairs, summary = [], [], {}
    for name, data in (("frozen_pro", frozen()), ("archived_dev_flash", flash_dev())):
        records, pairs, source = replay(name, data)
        expected_count = 48 if name == "frozen_pro" else 12
        assert len(pairs) == expected_count and len(records) == 8 * expected_count
        policies = {p: stat([r for r in records if r["policy"] == p]) for p in sorted({r["policy"] for r in records})}
        transitions = Counter((r["expected"] or "UNRATED", r["identify"], r["verify"]) for r in pairs)
        summary[name] = dict(source=source, policies=policies, transitions={" / ".join(k): v for k, v in sorted(transitions.items())})
        all_records.extend(records)
        all_pairs.extend(pairs)
    save_csv("policy_cases.csv", all_records)
    save_csv("stage_pairs.csv", all_pairs)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    for name, s in summary.items():
        print(name, s["transitions"])
        for p, r in s["policies"].items():
            print(p, *(r[k] for k in ("answers_on_answerable", "answers_on_insufficient", "errors_all", "decisions_correct", "calls", "tokens")))


if __name__ == "__main__":
    main()
