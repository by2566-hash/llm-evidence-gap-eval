"""Offline only. Validate both Dev manifests, replay in a disposable copy and recount pairs."""

import asyncio
from collections import Counter, defaultdict
from pathlib import Path
import json, shutil, tempfile, fcntl
import resume_dev as r


class Offline:
    async def stream(self, *args, **kwargs):
        raise RuntimeError("Missing frozen receipt")
        yield


def contrast(rows, study):
    results = {}
    for model in ("pro", "flash"):
        for stage, variant in sorted({(z["stage"], z["variant"]) for z in rows}):
            sets = defaultdict(dict)
            for z in rows:
                if (z["model"], z["stage"], z["variant"]) == (model, stage, variant):
                    case = sets[z["family"], z["rep"]]
                    r.require(z["arm"] not in case, "Duplicate position")
                    case[z["arm"]] = z
            arms = "AB" if study == "e10" else "A" if stage == "structured" else "APVG"
            r.require(
                set(sets) == {(i, j) for i in range(6) for j in range(1, 4)}
                and all(set(x) == set(arms) for x in sets.values()),
                "Missing logical positions",
            )
            group = {}

            def success(row):
                return int(
                    row["effective_alias_citation_proxy"]
                    if variant == "effective"
                    else row["action"] == "ABSTAIN"
                )

            for arm in arms:
                subset = [v[arm] for v in sets.values()]
                group[arm] = dict(
                    actions=dict(Counter(z["action"] for z in subset)),
                    proxy=sum(map(success, subset)),
                    ordered=sum(z["answer_last"] is True for z in subset),
                    readable=sum(z["answer_last"] is not None for z in subset),
                    supplied=sum(z["gap_supplied"] for z in subset),
                    reused=sum(z["reused"] for z in subset),
                    tokens=sum(z["tokens"] for z in subset),
                    policy=sum(z["policy_tokens"] for z in subset),
                )
            for left, right in ("AB", "AP", "AV", "VG"):
                if right not in arms:
                    continue
                diffs = {
                    (i, j): success(v[right]) - success(v[left])
                    for (i, j), v in sets.items()
                }
                family = [sum(diffs[i, j] for j in (1, 2, 3)) for i in range(6)]
                loo = [sum(family) - f for f in family]
                group[right + "-" + left] = dict(
                    gains=list(diffs.values()).count(1),
                    losses=list(diffs.values()).count(-1),
                    rounds=[sum(diffs[i, j] for i in range(6)) for j in (1, 2, 3)],
                    family=family,
                    loo=[min(loo), max(loo)],
                )
            results["/".join((model, stage, variant))] = group
    return results


async def audit():
    with (r.ROOT / "lock").open("rb") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = r.audit(r.ROOT)
        r.require(
            state["pending"] is None and not r.active_markers(r.ROOT), "In flight"
        )
        r.require(
            json.loads((r.ROOT / r.RECOVERY / "accounting.json").read_bytes()) == state,
            "Incomplete recovery",
        )
        copy = Path(tmp) / "snapshot"
        shutil.copytree(r.ROOT, copy)
        print(json.dumps(state))
        total = state["reserved_unknown_usd"]
        for study, size in r.dev.NUM.items():
            folder = copy / study
            rows = await r.dev.collect(
                copy,
                study,
                dict(pro=Offline(), flash=Offline()),
                ("pro", "flash"),
                (1, 2, 3),
            )
            jobs = r.dev.reviews(rows)
            for name, data in (("records", rows), ("reviews", jobs)):
                r.require(
                    [
                        json.loads(z)
                        for z in (folder / (name + ".jsonl")).read_bytes().splitlines()
                    ]
                    == data,
                    "Replay mismatch " + name,
                )
            summary = json.loads((folder / "summary.json").read_bytes())
            rebuilt = r.dev.summarize(rows)
            requests = sum(not z["reused"] for z in rows)
            cost = (
                sum(
                    r.amount(json.loads(p.read_bytes()), p.relative_to(folder).parts[0])
                    for p in folder.rglob("calls/*.json")
                )
                / 1e9
            )
            total += cost
            r.require(
                abs(total - summary["shared_budget_so_far_usd"]) < 1e-9
                and len(rows) == size
                and requests == state["by_study"][study],
                "Ledger mismatch",
            )
            rebuilt.update(
                protocol=r.KEY,
                study=study,
                requests=requests,
                review_requests=len(jobs),
                shared_budget_so_far_usd=summary["shared_budget_so_far_usd"],
            )
            r.require(json.loads(json.dumps(rebuilt)) == summary, "Summary mismatch")
            print(
                study,
                size,
                requests,
                len(jobs),
                cost,
                dict(Counter(z["action"] for z in rows)),
            )
            for k, v in contrast(rows, study).items():
                print(
                    k,
                    *[
                        a
                        + "="
                        + str(
                            (
                                d["actions"],
                                d["proxy"],
                                d["ordered"],
                                d["readable"],
                                d["supplied"],
                                d["reused"],
                                d["tokens"],
                                d["policy"],
                            )
                            if "actions" in d
                            else tuple(d.values())
                        )
                        for a, d in v.items()
                    ],
                )


if __name__ == "__main__":
    asyncio.run(audit())
