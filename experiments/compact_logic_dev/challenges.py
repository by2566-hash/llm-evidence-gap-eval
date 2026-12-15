"""Six new authored stress pairs plus an ineffective supplement per family."""

import random
from dataclasses import dataclass
from src.contracts import BlindCase, Choice, Pool, Span, digest
from src.pipeline import append_evidence


@dataclass(frozen=True)
class Task:
    question: str
    context: tuple
    options: tuple  # first decisive, second controlled distractor, then two other distractors
    answers: tuple
    proof: (
        tuple  # necessary original span numbers in the intended route, plus supplement
    )
    gap: str


TASKS = (
    Task(
        "Which route delivered more cartons per van in the dawn run, Vale or Moss?",
        (
            "Vale delivered 72 cartons using 4 vans at dawn.",
            "Moss delivered 85 cartons at dawn.",
            "Moss used 5 vans in the evening run.",
        ),
        (
            "Moss used 4 vans in the dawn run.",
            "Moss used 4 trailers in the dawn run.",
            "Moss used 4 vans the previous morning.",
            "Vale used 4 vans in the evening run.",
        ),
        ("Moss",),
        (1, 2),
        "Moss van count at dawn, or a decisive equivalent rate comparison.",
    ),
    Task(
        "Which station recorded the higher peak pressure in test J, Nilo or Karst?",
        (
            "Nilo recorded a peak pressure of 95 kPa in test J.",
            "Karst recorded a mean pressure of 85 kPa in test J.",
            "Karst recorded a peak pressure of 108 kPa in test K.",
        ),
        (
            "Karst recorded a peak pressure of 0.09 MPa in test J.",
            "Karst had a rated pressure limit of 0.12 MPa in test J.",
            "Nilo recorded a mean pressure of 0.08 MPa in test J.",
            "Karst recorded a peak pressure of 0.11 MPa in test L.",
        ),
        ("Nilo",),
        (1,),
        "Karst observed peak pressure in J or equivalent comparison.",
    ),
    Task(
        "Does Elm meet the orchard rebate rule?",
        (
            "A farm qualifies exactly when it has fewer than 30 trees and less than 800 credits of revenue.",
            "Elm has 18 trees.",
            "Elm reported 610 credits of profit.",
        ),
        (
            "Elm reported 900 credits of revenue.",
            "Elm reported 900 credits of inventory.",
            "Fir reported 900 credits of revenue.",
            "Elm spent 900 credits on land.",
        ),
        ("No", "ineligible", "not eligible"),
        (1,),
        "Elm revenue relative to the cutoff.",
    ),
    Task(
        "Is Arlo entitled to entry using the stated rule?",
        (
            "Entry is granted if and only if the visitor holds a valid red pass or is on the guest list.",
            "Arlo is not on the guest list.",
            "Arlo holds a valid blue pass.",
        ),
        (
            "Arlo holds a valid red pass.",
            "Arlo holds a valid red parking permit.",
            "Arlo requested a valid red pass.",
            "Mira holds a valid red pass.",
        ),
        ("Yes", "eligible"),
        (1,),
        "Whether Arlo holds a valid red pass.",
    ),
    Task(
        "Which ferry had the shorter crossing in race 2, Dune or Pine?",
        (
            "Pine crossed in 39 minutes in race 2.",
            "Dune departed earlier in race 2.",
            "Dune had a shorter crossing than Pine in race 1.",
        ),
        (
            "Pine's crossing took less time than Dune's in race 2.",
            "Pine's loading took less time than Dune's in race 2.",
            "Dune's crossing took 31 minutes in race 3.",
            "Dune unloaded before Pine in race 2.",
        ),
        ("Pine",),
        (),
        "Relative crossing time in race 2 or Dune duration for that race.",
    ),
    Task(
        "Was kiln V shut down before kiln W on Tuesday?",
        (
            "Kiln W shut down at noon on Tuesday.",
            "Kiln V began cooling before W on Tuesday.",
            "Kiln V shut down before W on Monday.",
        ),
        (
            "Kiln W shut down earlier than kiln V on Tuesday.",
            "Kiln W was loaded earlier than kiln V on Tuesday.",
            "Kiln V was shut down before W on Wednesday.",
            "Kiln W was inspected first on Tuesday.",
        ),
        ("No", "after W"),
        (),
        "Relative shutdown order on Tuesday or comparable shutdown time for V.",
    ),
)


def panel():
    for i, task in enumerate(TASKS):
        base = BlindCase(
            case_id=digest([task.question, task.context])[:18],
            question=task.question,
            sentences=tuple(
                Span(id=f"P{j}.S1", text=t) for j, t in enumerate(task.context, 1)
            ),
        )
        options = [Choice(id=digest([i, t])[:10], text=t) for t in task.options]
        gold = options[0].id
        random.Random(671 + i).shuffle(options)
        pool = Pool(case_id=base.case_id, options=tuple(options))
        for variant, idx in (("missing", None), ("effective", 0), ("ineffective", 1)):
            case = base
            if idx is not None:
                case = append_evidence(base, task.options[idx])
                case = case.model_copy(update={"case_id": digest(case)[:18]})
                assert len(case.sentences) == len(base.sentences) + 1
            yield i, variant, case, pool, gold
