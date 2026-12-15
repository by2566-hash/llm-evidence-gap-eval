"""Build prospective materials. Only fixed synthetic replays. There is no live transport."""

# ruff: noqa: E402
from replay import (
    m,
    sv,
    a,
    dev,
    sys,
    asyncio,
    asdict,
    canonical,
    no_network,
    Counter,
    HERE,
    digest,
)
from itertools import product, combinations
from difflib import SequenceMatcher
import csv
import random
import panels
import preflight

R = "For an answer, state the checklist premises as evidence for the conclusion you submit, preserving the polarity of each fact and every rule needed to justify that conclusion."
SEED = 461231
CAND = HERE / "prospective"
# Independent scenario drafts. Variables and truth tables are owner-side only.
# Signed atoms, no closed-world inference for missing propositions.
SPECS = [
    (
        "bypass",
        "Will audio take Q be broadcast?",
        "A take without a privacy veto is broadcast if and only if it has a producer release. A vetoed take is broadcast if and only if a station waiver explicitly overrides that veto. A producer release alone cannot lift a veto.",
        "veto release override",
        lambda v, r, w: w if v else r,
        False,
        [
            (2, "The producer released take Q."),
            (1, "A privacy veto is active on take Q."),
        ],
        [(-3, "No waiver overrides the veto on take Q.")],
        [(3, "A station waiver overrides the veto on take Q.")],
        "A waiver covers only a separate instrumental remake of Q.",
    ),
    (
        "exclusive",
        "Is punch card MX outside the set of readable cards?",
        "A punch card is readable exactly when its left and right edge marks differ in presence. Outside the readable set means not readable.",
        "left right",
        lambda left, right: left != right,
        True,
        [(1, "Card MX has a left edge mark.")],
        [(2, "Card MX also has a right edge mark.")],
        [(-2, "There is no right edge mark on MX.")],
        "The copy numbered MX2 has no right edge mark.",
    ),
    (
        "interval",
        "Does sample Z fall in the accepted viscosity band?",
        "A sample is in the accepted band exactly when its viscosity at 22 degrees is at least 6 and strictly less than 9 units.",
        "lower upper",
        lambda low, high: low and high,
        False,
        [(1, "At 22 degrees the viscosity of sample Z is at least 6 units.")],
        [(-2, "At 22 degrees the viscosity of Z is 9 units or higher.")],
        [(2, "At 22 degrees the viscosity of Z is below 9 units.")],
        "At 30 degrees the viscosity of Z is below 9 units.",
    ),
    (
        "one_way",
        "Is the Luma job excluded from the set of scheduled jobs?",
        "A clock lock is necessary for scheduling. With a clock lock, either high priority or a sponsor code guarantees scheduling. Other routes with a clock lock are possible. Excluded means not scheduled.",
        "lock high sponsor other",
        lambda lock, h, s, o: lock and (h or s or o),
        True,
        [(-2, "Luma has low priority, not high priority.")],
        [(-1, "Luma has no clock lock.")],
        [(1, "Luma has a clock lock."), (3, "Luma has a sponsor code.")],
        "The clock lock for the earlier job Lumo is absent.",
    ),
    (
        "cap",
        "Does a rebate apply to transaction VB?",
        "A rebate applies exactly when at least one of two criteria holds. The fee exceeds the local cap or the fee exceeds the regional cap. Equality alone does not qualify.",
        "local regional",
        lambda a, b: a or b,
        False,
        [(-1, "The fee on VB equals the local cap.")],
        [(-2, "The regional cap is higher than the fee on VB.")],
        [(2, "The regional cap is lower than the fee on VB.")],
        "The fee on transaction BV exceeds the regional cap.",
    ),
    (
        "exception",
        "Does nest K remain outside the census tally?",
        "A nest enters the tally precisely when at least one of two sightings is confirmed and no duplicate objection is outstanding. The two sightings are dawn and dusk. An objection is outstanding exactly when filed but not cleared. Outside means not counted.",
        "dawn dusk filed cleared",
        lambda d, b, f, c: (d or b) and (not f or c),
        True,
        [
            (1, "The dawn sighting at nest K is confirmed."),
            (3, "A duplicate objection was filed for nest K."),
        ],
        [(-4, "The objection for nest K has not been cleared.")],
        [(4, "The objection for nest K has been cleared.")],
        "An objection was cleared for nest H.",
    ),
    (
        "routes",
        "Will dataset XR receive a public identifier?",
        "An identifier is assigned exactly when the number of approvals exceeds the number of objections. The only possible approvals are from the author and the curator, one each. There can be at most one objection.",
        "author curator objection",
        lambda a, b, c: int(a) + int(b) > int(c),
        False,
        [(1, "The author approved XR."), (3, "One objection was filed against XR.")],
        [(-2, "The curator did not approve XR.")],
        [(2, "The curator approved XR.")],
        "The curator approved dataset XQ.",
    ),
    (
        "quota",
        "Is schedule RP outside the set of balanced schedules?",
        "A schedule is balanced exactly when exactly two of the three shifts, dawn, noon and dusk, are staffed. Outside means not balanced.",
        "dawn noon dusk",
        lambda a, b, c: sum((a, b, c)) == 2,
        True,
        [(1, "RP has staff at dawn."), (2, "RP has staff at noon.")],
        [(3, "RP also has staff at dusk.")],
        [(-3, "The dusk shift on RP is unstaffed.")],
        "The dusk shift on the previous schedule is unstaffed.",
    ),
]


def cases():
    for f, (axis, q, rule, names, fn, invert, common, neg, pos, lure) in enumerate(
        SPECS
    ):
        truth = {
            "".join(map(str, b)): int(bool(fn(*b)) != invert)
            for b in product((0, 1), repeat=len(names.split()))
        }
        if axis == "interval":
            del truth["00"]  # no real number can be below 6 and at least 9
        for var, extra in zip(
            ("negative", "unknown", "alternative", "lure"), (neg, [], pos, [])
        ):
            facts = common + extra

            def possible(idx):
                return {
                    b: y
                    for b, y in truth.items()
                    if all(
                        int(b[abs(facts[k][0]) - 1]) == int(facts[k][0] > 0)
                        for k in idx
                    )
                }

            ids = range(len(facts))
            full = possible(ids)
            paths = []
            for n in range(1, len(facts) + 1):
                for idx in combinations(ids, n):
                    if len(set(possible(idx).values())) == 1 and not any(
                        set(p) <= set(idx) for p in paths
                    ):
                        paths.append(idx)
            assert full and bool(extra) == bool(paths)
            ans = (
                ("Yes" if (var == "alternative") != invert else "No") if paths else None
            )
            items = dict(rule=rule, lure=lure if var == "lure" else None)
            for i in range(len(common) + max(len(neg), len(pos))):
                items[str(i)] = facts[i][1] if i < len(facts) else None
            it = panels.make(
                "e12r",
                f,
                var,
                q,
                items,
                [["rule", *map(str, p)] for p in paths],
                ans,
                axis,
                truth=truth,
                atoms=names.split(),
                compatible=list(full),
                signed=[i for i, _ in facts],
            )
            if axis != "interval":
                a.verify_truth(it)
            else:
                assert "00" not in full and len(truth) == 3
                assert (
                    set(full.values()) == ({"No": {0}, "Yes": {1}, None: {0, 1}}[ans])
                )
                assert paths == (
                    {"negative": [(1,)], "alternative": [(0, 1)]}.get(var, [])
                )
            yield it


def edit(p, arm):
    assert arm in ("A", "R")
    base = m.edit(p, "e12", "A")
    marker = " On ABSTAIN fill gap_detail:"
    assert base.count(marker) == 1 and R not in base
    out = base if arm == "A" else base.replace(marker, " " + R + marker)
    assert (
        out.replace(" " + R, "") == base
        and out.split(dev.RULE)[1] == base.split(dev.RULE)[1]
    )
    assert not any(rule in out for rule in m.RULES.values())
    return out


def jobs(items, prompts):
    rng = random.Random(SEED)
    for rep in sv.ROUNDS:
        blocks = [(model, i) for model in sv.MODELS for i in range(len(items))]
        rng.shuffle(blocks)
        order = {}
        for model in sv.MODELS:
            for v in sorted({x["variant"] for x in items}):
                ids = [i for i, x in enumerate(items) if x["variant"] == v]
                rng.shuffle(ids)
                for j, i in enumerate(ids):
                    order[model, i] = "AR" if j % 2 else "RA"
        for model, i in blocks:
            it = items[i]
            cfg = sv.MODELS[model]
            assert (
                cfg.temperature == 0
                and cfg.thinking is False
                and cfg.max_tokens == 6000
            )
            for arm in order[model, i]:
                assert (
                    len(prompts[arm].encode())
                    + len(canonical(it["visible"]).encode())
                    + 4096
                    < sv.BOUND
                )
                yield dict(
                    model=model,
                    rep=rep,
                    index=i,
                    arm=arm,
                    family=it["family"],
                    variant=it["variant"],
                    axis=it["axis"],
                    payload=digest(it["visible"]),
                    request=digest(
                        [asdict(cfg), "structured", prompts[arm], it["visible"]]
                    ),
                )


async def plan():
    base = await m.prompt()
    assert R in (m.HERE / "E12_R.md").read_text()
    prompts = {x: edit(base, x) for x in "AR"}
    items = list(cases())
    slots = list(jobs(items, prompts))
    assert len(slots) == 384 and set(Counter(j["request"] for j in slots).values()) == {
        3
    }
    assert len({j["payload"] for j in slots}) == 32
    for i in range(0, len(slots), 2):
        x, y = slots[i : i + 2]
        assert {x["arm"], y["arm"]} == set("AR") and all(
            x[k] == y[k] for k in x if k not in ("arm", "request")
        )
    assert set(
        Counter(
            (j["model"], j["rep"], j["variant"], j["arm"]) for j in slots[::2]
        ).values()
    ) == {4}
    past = preflight.previous() | {
        r["visible"]["question"] for k in ("e11", "e12") for r in m.panel(k)
    }
    near = [
        max(
            (
                SequenceMatcher(
                    None, preflight.normalized(s[1]), preflight.normalized(q)
                ).ratio(),
                q,
            )
            for q in sorted(past)
        )
        for s in SPECS
    ]
    assert max(near)[0] < 0.85
    meta = dict(
        seed=SEED,
        prior_questions=len(past),
        nearest=near,
        upstream=dev.identity(),
        configs={k: asdict(c) for k, c in sv.MODELS.items()},
        prices=sv.PRICES,
        prompts=prompts,
        items=items,
        slots=slots,
    )
    return meta


async def main():
    sys.addaudithook(no_network)
    meta = await plan()
    CAND.mkdir(exist_ok=True)
    (CAND / "owner_plan.json").write_text(canonical(meta) + "\n")
    lines = [
        "# Independent content review",
        "Use only the supplied facts. Supply a minimal proof or two consistent assignments with opposing answers. Flag ambiguity and substantial similarity to known material.",
    ]
    with (CAND / "review.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "case",
                "answerable",
                "answer_or_gap",
                "proof_or_two_worlds",
                "ambiguity",
                "decision",
                "reviewer",
            ]
        )
        for it in sorted(
            meta["items"], key=lambda x: digest(["content", x["visible"]])
        ):
            tag = digest(it["visible"])[:10]
            wr.writerow([tag] + [""] * 6)
            lines.extend(
                [
                    "## " + tag,
                    it["visible"]["question"],
                    *[
                        "[" + s["id"] + "] " + s["text"]
                        for s in it["visible"]["sentences"]
                    ],
                ]
            )
    (CAND / "cases.md").write_text("\n\n".join(lines) + "\n")
    print(
        "HOLD • offline plan",
        digest(meta),
        "32 inputs / 192 blocks / 384 generations / 768 checks",
        max(meta["nearest"])[0],
    )


if __name__ == "__main__":
    asyncio.run(main())
