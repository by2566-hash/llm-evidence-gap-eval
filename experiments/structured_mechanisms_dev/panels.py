"""Original synthetic development material. No scoring data in the visible payload."""

from itertools import product, combinations
import random

# Every rule is biconditional. Literals are signed one-based atom indices.
# name, question, rule, atoms, function, ask complement, common, decisive, alternative, lure
LOGIC = [
    (
        "binding",
        "Does folio Jex qualify for binding?",
        "A folio qualifies for binding exactly when its pages are dry and it has either a spine code or a brass tab.",
        ["dry pages", "spine code", "brass tab"],
        lambda a, b, c: a and (b or c),
        False,
        [(3, "Folio Jex carries a brass tab.")],
        [(-1, "The pages of Jex are still wet.")],
        [(1, "Every page in folio Jex is dry.")],
        "Only the outer jacket of Jex was checked for dryness. It was dry.",
    ),
    (
        "dock",
        "Is berth Muldo excluded from the night rota?",
        "A berth is on the night rota if and only if it has a lamp and a bell together, or it has a beacon. Excluded means not on the rota.",
        ["lamp", "bell", "beacon"],
        lambda a, b, c: (a and b) or c,
        True,
        [(-2, "Berth Muldo lacks a bell.")],
        [(-3, "There is no beacon at Muldo.")],
        [(3, "A beacon is installed at Muldo.")],
        "The beacon at adjacent berth Tivel is in service.",
    ),
    (
        "print",
        "Will plate Sorn get the violet imprint?",
        "A plate receives the violet imprint exactly if at least two of three inspections pass: texture, width and balance.",
        ["texture pass", "width pass", "balance pass"],
        lambda a, b, c: sum([a, b, c]) >= 2,
        False,
        [(-1, "Sorn failed the texture inspection.")],
        [(-3, "Sorn also failed the balance inspection.")],
        [(2, "Sorn passed width inspection."), (3, "Sorn passed balance inspection.")],
        "Sorn passed the color inspection.",
    ),
    (
        "routing",
        "Does parcel Zubi fail the automated routing test?",
        "A parcel passes the automated routing test exactly when it has both a ribbon and a code, or both a chip and a notch. Failing is the opposite of passing.",
        ["ribbon", "code", "chip", "notch"],
        lambda a, b, c, d: (a and b) or (c and d),
        True,
        [(-2, "Zubi has no code."), (3, "A chip is present on parcel Zubi.")],
        [(-4, "Parcel Zubi has no notch.")],
        [(4, "A notch was cut into Zubi and is still present.")],
        "The shipping bin containing Zubi has a notch.",
    ),
    (
        "gallery",
        "Is exhibit Wexa eligible for the upper gallery?",
        "An exhibit is eligible for the upper gallery if and only if it is insured, has a rail mount or a wall mount (or both), and is not on loan.",
        ["insured", "rail mount", "wall mount", "on loan"],
        lambda a, b, c, d: a and (b or c) and not d,
        False,
        [(1, "Wexa is insured."), (2, "Wexa has a rail mount.")],
        [(4, "Wexa is currently on loan.")],
        [(-4, "Wexa is not on loan.")],
        "The pedestal under Wexa is on loan.",
    ),
    (
        "relay",
        "Is signal Navo outside the relay schedule?",
        "A signal is scheduled for relay exactly when both tests pass: it has at least one of a prefix and a suffix, and it has at least one of a pulse and a tone. Outside means unscheduled.",
        ["prefix", "suffix", "pulse", "tone"],
        lambda a, b, c, d: (a or b) and (c or d),
        True,
        [(2, "Navo has a suffix."), (-4, "Navo has no tone.")],
        [(-3, "Navo has no pulse.")],
        [(3, "A pulse is part of Navo.")],
        "The relay station transmits a separate test pulse.",
    ),
    (
        "tuning",
        "Does bell Orxi meet the tuning standard?",
        "A bell meets the tuning standard if and only if it has a shop seal, or it passes both pitch and decay tests without a crack.",
        ["shop seal", "pitch pass", "decay pass", "cracked"],
        lambda a, b, c, d: a or (b and c and not d),
        False,
        [(4, "Bell Orxi has a crack."), (2, "Orxi passed its pitch test.")],
        [(-1, "Orxi has no shop seal.")],
        [(1, "Orxi bears the shop seal.")],
        "Orxi has a freight seal. Bells may carry several different seals.",
    ),
    (
        "canopy",
        "Does plot Hemu fall outside the shade program?",
        "A plot is in the shade program if and only if it has a canopy and at least two of these features: a bench, a pool and a screen. Outside means not in the program.",
        ["canopy", "bench", "pool", "screen"],
        lambda a, b, c, d: a and sum([b, c, d]) >= 2,
        True,
        [(2, "Hemu has a bench."), (4, "Hemu has a screen.")],
        [(-1, "There is no canopy over Hemu.")],
        [(1, "A canopy covers Hemu.")],
        "A canopy covers adjacent plot Imbi.",
    ),
]

# axis, question, bridge, background, applicable, minimal contrast, paraphrase, answer
MATCH = [
    (
        "entity",
        "Which kiln fired the tile carrying motif Bexan?",
        "Tile Horo bears motif Bexan.",
        "Tile Rima was glazed at Dult.",
        "Tile Horo was fired in kiln Pavi.",
        "Tile Rima was fired in kiln Pavi.",
        "Kiln Pavi did the firing for tile Horo.",
        "Pavi",
    ),
    (
        "entity",
        "Who mounted the lens used by camera Ursa-8?",
        "Ursa-8 uses lens Nokel.",
        "Lens Runo arrived on Monday.",
        "Dova mounted lens Nokel.",
        "Dova mounted lens Runo.",
        "Lens Nokel was mounted by Dova.",
        "Dova",
    ),
    (
        "attribute",
        "What was the tare mass in grams of the crate containing the Opal spool?",
        "The Opal spool was packed in crate Q71.",
        "Crate Q71 arrived at gate 6.",
        "Crate Q71 had a tare mass of 470 grams.",
        "Crate Q71 had a gross mass of 470 grams.",
        "Crate Q71 weighed 470 grams when empty.",
        "470 grams",
    ),
    (
        "attribute",
        "How many seats were installed in the hall hosting Wave Night?",
        "Wave Night took place in Idra Hall.",
        "The doors opened at seven.",
        "Idra Hall had 286 seats installed.",
        "Idra Hall had 286 seats reserved.",
        "The installed seating in Idra Hall totaled 286 seats.",
        "286",
    ),
    (
        "relation",
        "Who translated the diary bearing catalog code JZ9?",
        "The diary Cloud Oar has catalog code JZ9.",
        "Cloud Oar has five chapters.",
        "Raviq translated Cloud Oar.",
        "Raviq edited Cloud Oar.",
        "The translation of Cloud Oar was by Raviq.",
        "Raviq",
    ),
    (
        "relation",
        "Which workshop restored the clock in the east vestibule?",
        "The clock in the east vestibule is called Mitu.",
        "Mitu has a silver face.",
        "Workshop Okel restored Mitu.",
        "Workshop Okel photographed Mitu.",
        "Mitu was restored by workshop Okel.",
        "Okel",
    ),
    (
        "direction",
        "Which club lent a banner to the host of the Fern meet?",
        "Club Selka hosted the Fern meet.",
        "The banner was indigo.",
        "Club Daro lent a banner to Club Selka.",
        "Club Selka lent a banner to Club Daro.",
        "Club Selka borrowed a banner from Club Daro.",
        "Daro",
    ),
    (
        "direction",
        "Which office sent a memo to the office assigned to corridor 17?",
        "Office Xiri was assigned to corridor 17.",
        "The memo was on yellow paper.",
        "Office Kelm sent a memo to Office Xiri.",
        "Office Xiri sent a memo to Office Kelm.",
        "Office Xiri received a memo from Office Kelm.",
        "Kelm",
    ),
    (
        "time",
        "How many dancers performed in the 2018 edition of the event run by the Tyvi Guild?",
        "Tyvi Guild runs the Flax Parade.",
        "The parade uses woven costumes.",
        "In 2018 the Flax Parade featured 43 dancers.",
        "In 2019 the Flax Parade featured 43 dancers.",
        "The 2018 Flax Parade had 43 dancers performing.",
        "43",
    ),
    (
        "time",
        "What room held the afternoon session of the course taught by Tova Lin?",
        "Tova Lin taught Shell Geometry.",
        "Shell Geometry includes a field exercise.",
        "Shell Geometry met in room 42 in the afternoon.",
        "Shell Geometry met in room 42 in the morning.",
        "Room 42 was the afternoon venue for Shell Geometry.",
        "42",
    ),
    (
        "scope",
        "How many members were in the junior section of the choir directed by Elin Ko?",
        "Elin Ko directed the Flume Choir.",
        "The Flume Choir rehearses weekly.",
        "The junior section of the Flume Choir had 34 members.",
        "The whole Flume Choir had 34 members.",
        "The Flume Choir counted 34 members in its junior section.",
        "34",
    ),
    (
        "scope",
        "How many manuscripts were in the annex of the library founded by Jera Noll?",
        "Jera Noll founded the Coda Library.",
        "The Coda Library lends maps.",
        "The annex of Coda Library housed 156 manuscripts.",
        "All of Coda Library housed 156 manuscripts.",
        "Coda Library kept 156 manuscripts in its annex.",
        "156",
    ),
]


def make(study, f, variant, q, items, paths, answer, axis, **meta):
    keys = list(items)
    random.Random(12122026 + f).shuffle(keys)
    ids = {k: f"P{i}.S1" for i, k in enumerate([k for k in keys if items[k]], 1)}
    visible = dict(
        question=q, sentences=[dict(id=i, text=items[k]) for k, i in ids.items()]
    )
    return dict(
        study=study,
        family=f,
        variant=variant,
        axis=axis,
        visible=visible,
        answer=answer,
        paths=[sorted(ids[k] for k in path) for path in paths],
        mapping=ids,
        **meta,
    )


def panel(study):
    if study == "e11":
        for f, (axis, q, bridge, background, good, bad, alt, answer) in enumerate(
            MATCH
        ):
            for v, last in zip(
                ("applicable", "distractor", "deleted", "equivalent"),
                (good, bad, None, alt),
            ):
                yield make(
                    study,
                    f,
                    v,
                    q,
                    dict(bridge=bridge, context=background, target=last),
                    [["bridge", "target"]] if v in ("applicable", "equivalent") else [],
                    answer if v in ("applicable", "equivalent") else None,
                    axis,
                    required=good,
                    contrast=bad,
                )
        return
    assert study == "e12"
    for f, (name, q, rule, atoms, fn, invert, common, neg, alt, lure) in enumerate(
        LOGIC
    ):
        worlds = list(product((False, True), repeat=len(atoms)))
        for v, more in zip(
            ("negative", "unknown", "alternative", "lure"), (neg, [], alt, [])
        ):
            facts = common + more

            def outcomes(indices):
                return {
                    bits: bool(fn(*bits)) != invert
                    for bits in worlds
                    if all(
                        bits[abs(facts[i][0]) - 1] == (facts[i][0] > 0) for i in indices
                    )
                }

            full = outcomes(range(len(facts)))
            assert full and len(set(full.values())) == (1 if more else 2)
            assert not more or set(full.values()) == {(v == "alternative") != invert}
            minimal = []
            if more:
                for n in range(1, len(facts) + 1):
                    for ids in combinations(range(len(facts)), n):
                        if (
                            not any(set(p) <= set(ids) for p in minimal)
                            and len(set(outcomes(ids).values())) == 1
                        ):
                            minimal.append(ids)
            items = {
                "rule": rule,
                "lure": lure if v == "lure" else None,
                **{str(i): s for i, (_, s) in enumerate(facts)},
            }
            # Fixed slot for the removed premise keeps all surviving facts in the same order.
            for j in range(len(facts), len(common) + max(len(neg), len(alt))):
                items[str(j)] = None
            yield make(
                study,
                f,
                v,
                q,
                items,
                [["rule"] + [str(i) for i in p] for p in minimal],
                ("Yes" if next(iter(full.values())) else "No") if more else None,
                name,
                atoms=atoms,
                signed=[a for a, _ in facts],
                invert=invert,
                truth={
                    "".join(str(int(t)) for t in bits): int(fn(*bits) != invert)
                    for bits in worlds
                },
                compatible=["".join(str(int(t)) for t in bits) for bits in full],
            )
