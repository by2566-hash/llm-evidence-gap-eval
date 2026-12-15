"""Independent offline reconstruction of Test counts from attempts, key and sealed ratings."""

import hashlib, json, random, sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from zipfile import ZipFile
from pathlib import Path
import score_luna_a as score

ROOT = Path(__file__).resolve().parents[1]
O = score.OUT
A = ROOT / "runs/frozen_test_v4pro/arms"
MAIN = "main_with_gap"
SELECT = "selector_without_gap"
ORACLE = "oracle_recovery"


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def require(test, what):
    if not test:
        raise ValueError(what)


def verify():
    zpath = O / "results.zip"
    require(
        score.sha(zpath) == (O / "results.zip.sha256").read_text().split()[0],
        "zip digest",
    )
    with ZipFile(zpath) as z:
        require(z.testzip() is None, "zip CRC")
        files = z.read("SHA256SUMS")
        require(files == (O / "SHA256SUMS").read_bytes(), "index")
        for line in files.decode().splitlines():
            checksum, name = line.split(None, 1)
            require(
                z.read(name) == (O / name).read_bytes()
                and score.sha(O / name) == checksum,
                name,
            )
    manifest, mats, mapping, bodies, cal = score.preflight()
    saved = read(O / "manifest.json")
    require(
        {**manifest, "cap_nano": score.NANO} == saved == read(O / "started.json"),
        "manifest",
    )
    require(
        mapping == read(O / "mapping.json") and cal == read(O / "calibration.json"),
        "mapping or Dev",
    )
    with closing(
        sqlite3.connect((O / "budget.sqlite3").as_uri() + "?mode=ro", uri=True)
    ) as db:
        receipts, _ = score.replay(db, bodies)
        db.row_factory = sqlite3.Row
        attempts = [dict(x) for x in db.execute("select * from attempts order by id")]
        require(attempts == rows(O / "attempts.jsonl"), "ledger")
    require(set(receipts) == set(bodies) and len(receipts) == 203, "response coverage")
    account = read(O / "accounting.json")
    require(
        sum(x["cost"] for x in attempts)
        == round(account["exposure_usd"] * 1e9)
        <= score.NANO,
        "cost",
    )
    raw = rows(O / "ratings.jsonl")
    grades = {r["key"]: r["rating"] for r in raw}
    require(
        len(raw) == len(grades) == 307 and set(mapping) == set(grades), "rating keys"
    )
    for k, d in mapping.items():
        g = score.LUNA.read_grade(mats[k], bodies.get(d), receipts.get(d))
        require(g["status"] == "valid" and g["fields"] == grades[k], k)
    # Screen positive semantic judgments for answer-field discrepancies.
    # This is a consistency screen, not another semantic grading rule.
    flags = defaultdict(list)
    for k, (_, candidate, ref) in mats.items():
        aliases = {v.casefold().strip(" .") for v in ref.acceptable_answers}
        if (
            grades[k]["answer_correct"] is True
            and candidate.answer.casefold().strip(" .") not in aliases
        ):
            flags[mapping[k]].append(k)
    require(len(flags) == 2, "Check positive grades with non-literal answer aliases")
    issues = []
    for wire, keys in flags.items():
        c, candidate, ref = mats[keys[0]]
        if candidate.answer == "1826-12-03":
            require("3 December 1826" in ref.acceptable_answers, "date alias")
            note = "Equivalent ISO date"
        else:
            require(
                candidate.answer == "Gytha Thorkelsdóttir"
                and "Emma of Normandy" in ref.acceptable_answers
                and len(keys) == 4
                and all(grades[k]["answer_supported"] is False for k in keys),
                "unresolved field disagreement",
            )
            note = "Judge used explanation conclusion. Correctness flag unreliable. Joint recovery stays false."
        issues.append(dict(request=wire, logical_keys=keys, case=c.case_id, note=note))
    return grades, account, score.sha(zpath), issues


def audit():
    grades, account, sha, issues = verify()
    summary = read(O / "summary.json")
    families = sorted(
        read(ROOT / "step2/preview_test/owner/key.json"), key=lambda x: x["qid"]
    )
    seen = set()
    for f in families:
        require(not seen.intersection(f["group_keys"]), "shared source")
        seen.update(f["group_keys"])
    require(len(families) == 12, "family count")
    attempts = {}
    for arm in [MAIN, SELECT, ORACLE]:
        for path in (A / arm / "attempts").glob("*.json"):
            r = read(path)
            key = (arm, r["method"], r["case_id"], r["repair_mode"])
            require(key not in attempts, "duplicate task")
            attempts[key] = r
    traces = {r["key"]: r["data"] for r in rows(A / MAIN / "stage3_walker.jsonl")}
    stats = defaultdict(lambda: defaultdict(list))

    def push(method, metric, flag):
        stats[method][metric].append(int(flag))

    def rating(r, output, stage="diagnosis", opt=None):
        return grades[score.digest([r["run_id"], r["case_id"], stage, opt, output])]

    def strict(g):
        return (
            g["decision_correct"]
            and g["gap_coverage"] == "complete"
            and g["extra_gap_requests"] is False
        )

    def success(g):
        return bool(g["answer_correct"] and g["answer_supported"])

    moves = Counter()
    transitions = Counter()
    details = []
    chain = {}
    for method in (
        "direct",
        "structured",
        "identify_verify",
        "certify_fixed",
        "combined",
    ):
        for n, f in enumerate(families, 1):
            for cond, cid in f["case_ids"].items():
                r = attempts[MAIN, method, cid, "none"]
                d = r.get("diagnosis") or {}
                g = rating(r, d) if d else {}
                yes = d.get("decision") == "ANSWER"
                no = d.get("decision") == "ABSTAIN"
                sufficient = cond in ("complete", "repair-correct")
                require((yes or no) == (r["attempt_status"] == "VALID"), "status")
                push(method, "errors", not d)
                push(method, "coverage", yes)
                push(
                    method,
                    "unsupported_all",
                    yes and (not sufficient or not g["answer_supported"]),
                )
                if sufficient:
                    push(method, "unnecessary_abstention_" + cond.replace("-", "_"), no)
                    push(method, "sufficient_supported_correct", yes and success(g))
                else:
                    push(
                        method, "gap_id_recall", no and g["gap_coverage"] == "complete"
                    )
                    push(method, "gap_id_strict", no and strict(g))
                    if cond == "incomplete":
                        push(method, "gap_id_strict_incomplete", no and strict(g))
                if method == "combined" and d:
                    if cond == "incomplete":
                        chain[cid] = dict(
                            family=n,
                            report="null"
                            if yes
                            else "strict"
                            if strict(g)
                            else "non_strict",
                        )
                    t = traces[r["run_id"]]
                    require(t["before_reread"] == d, "reread drift")
                    i = t["initial"]
                    ig = rating(r, i)
                    a, b = [success(x) if sufficient else strict(x) for x in (ig, g)]
                    moves[int(a), int(b)] += 1
                    transitions[cond, i["decision"], d["decision"]] += 1
                    if i["decision"] != d["decision"] or a != b:
                        details.append(
                            dict(
                                family=n,
                                condition=cond,
                                case=cid,
                                initial=i["decision"],
                                final=d["decision"],
                                before=a,
                                after=b,
                            )
                        )
            cid = f["case_ids"]["incomplete"]
            for arm, mode in [
                (MAIN, "selector"),
                (ORACLE, "oracle"),
                (SELECT, "selector"),
            ]:
                if arm == SELECT and method != "combined":
                    continue
                m = method if arm != SELECT else "without"
                r = attempts[arm, method, cid, mode]
                option = (
                    r.get("selection")
                    if mode == "selector"
                    else r.get("oracle_option_id")
                )
                hit = option == f["positive"]
                if mode == "selector":
                    push(m, "selection_accuracy", hit)
                repair = r.get("repair")
                ok = (
                    hit
                    and repair is not None
                    and repair["decision"] == "ANSWER"
                    and success(rating(r, repair, "repair", option))
                )
                push(m, "supported_recovery_" + mode, ok)
                if method == "combined":
                    require(repair is not None, "Missing Combined repair")
                    grade = rating(r, repair, "repair", option)
                    label = (
                        "ineffective"
                        if not hit
                        else "abstained"
                        if repair["decision"] == "ABSTAIN"
                        else ("correct" if grade["answer_correct"] else "wrong")
                        + (
                            "_supported"
                            if grade["answer_supported"]
                            else "_unsupported"
                        )
                    )
                    require(
                        summary["repair_breakdown"][arm][cid] == label,
                        "family partition",
                    )
                    chain[cid][arm] = label
    main = summary["table1_main"]
    sel = summary["table2_selector_ablation"]
    totals = {}
    for m, values in stats.items():
        totals[m] = {k: sum(v) for k, v in values.items()}
        for k, v in values.items():
            if k in ("errors", "sufficient_supported_correct"):
                continue
            if m == "without":
                ref = sel["arms"]["combined_without_gap"]
            elif k.endswith("_oracle"):
                ref = summary["table2_oracle"]["arms"][m]
            else:
                ref = main["arms"][m]
            out = ref["metrics"][k]
            require(
                (out["numerator_confirmed"], out["denominator"], out["pending"])
                == (sum(v), len(v), 0),
                m + k,
            )
    for key, tab, left in [
        ("gap_id_strict_incomplete", main, "certify_fixed"),
        ("gap_id_strict", main, "certify_fixed"),
        ("unsupported_all", main, "certify_fixed"),
        ("selection_accuracy", sel, "without"),
        ("supported_recovery_selector", sel, "without"),
    ]:
        pairs = list(zip(stats[left][key], stats["combined"][key]))
        p = tab["paired"][key]
        changes = [b - a for a, b in pairs]
        per = len(pairs) // 12
        clusters = [sum(changes[i : i + per]) for i in range(0, len(pairs), per)]
        rng = random.Random(1011)
        samples = sorted(
            sum(clusters[int(12 * rng.random())] for _ in range(12)) / len(pairs)
            for _ in range(1000)
        )
        require(
            [samples[24], samples[974]] == p["group_bootstrap_95"]
            and changes.count(1) == p["right_only_1"]
            and changes.count(-1) == p["left_only_1"]
            and sum(changes) / len(pairs) == p["right_minus_left"],
            key,
        )
    for name in ("reader_to_walker", "reader_to_seal", "walker_to_seal"):
        ref = summary["table3_verification"]["transitions"][name]
        counts = Counter(moves)
        if name == "walker_to_seal":
            counts = Counter()
            for (_, b), v in moves.items():
                counts[b, b] += v
        for (a, b), k in [
            ((0, 0), "wrong_to_wrong"),
            ((0, 1), "wrong_to_correct"),
            ((1, 0), "correct_to_wrong"),
            ((1, 1), "correct_to_correct"),
        ]:
            require(ref[k] == counts[a, b], name + k)
    sensitivity = {}
    for key in ("selection_accuracy", "supported_recovery_selector"):
        changes = [b - a for a, b in zip(stats["without"][key], stats["combined"][key])]
        sensitivity[key] = [(sum(changes) - x) / 11 for x in changes]
    return dict(
        answer_field_screen=issues,
        leave_one_family_out_post_hoc=sensitivity,
        repair_path_by_family=chain,
        archive_sha256=sha,
        accounting=account,
        counts=totals,
        stage_changes=details,
        actions={"/".join(k): v for k, v in transitions.items()},
        paired_intervals_verified=5,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
