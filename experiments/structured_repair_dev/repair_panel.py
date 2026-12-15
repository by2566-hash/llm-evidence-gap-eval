"""Authored diagnostic Dev cases. The original Test set is never read here."""

from dataclasses import dataclass
from src.contracts import BlindCase, Span, digest
from src.pipeline import append_evidence


@dataclass(frozen=True)
class Family:
    question: str
    base: tuple[str, ...]
    positive: str
    negative: str
    answer: str
    proof: tuple[int, ...]


FAMILIES = (
    Family(
        "Which city hosted the residency of the illustrator of Silt?",
        (
            "Kora illustrated Silt, which Tavi wrote.",
            "Tavi completed a residency in Corin.",
            "Kora was born in Beron.",
        ),
        "Kora and Juno completed their residencies in Vela and Nemi, respectively.",
        "Juno and Tavi completed their residencies in Vela and Corin, respectively.",
        "Vela",
        (1,),
    ),
    Family(
        "In what year did the managing board of Tern Hall adopt its current charter?",
        (
            "Tern Hall opened in 1986.",
            "The Harrow Board manages Tern Hall.",
            "The Harrow Board drafted its current charter in 1996.",
        ),
        "In 1998 the Harrow Board adopted its current charter after a public vote.",
        "In 1998 the Harrow Board adopted its current budget after a public vote.",
        "1998",
        (2,),
    ),
    Family(
        "Who supervised the engineer of Project Reed?",
        (
            "Rin designed the logo for Project Reed.",
            "Rin was supervised by Cali.",
            "The engineer of Project Reed was Eno.",
        ),
        "Pia listed her two supervisees, Eno and Vic, in the annual report.",
        "Pia listed her two collaborators, Eno and Vic, in the annual report.",
        "Pia",
        (3,),
    ),
    Family(
        "What was the winter flow rate in liters per minute at the outlet fed by pump R?",
        (
            "Pump R feeds only outlet L.",
            "Outlet L discharged 9 liters per minute in summer.",
            "Outlet F discharged 7 liters per minute in winter.",
        ),
        "In winter outlet L discharged 14 liters per minute.",
        "In winter outlet L was rated for a maximum of 14 liters per minute.",
        "14",
        (1,),
    ),
    Family(
        "Which label issued the first album of the composer of Frost?",
        (
            "The film Frost was directed by Liri.",
            "Liri released a first album with Acre.",
            "Ona composed the music for Frost.",
        ),
        "Under the label Meral, Ona released a debut album.",
        "Under the label Meral, Ona released a third album.",
        "Meral",
        (3,),
    ),
    Family(
        "Which laboratory tested the batch from the mill that supplied Elm Bakery?",
        (
            "Delta Mill supplied Elm Bakery.",
            "The batch from Rowan Mill was tested by Ora Lab.",
            "Elm Bakery is inspected by Moss Lab.",
        ),
        "Delta Mill's batch underwent testing at Quill Lab.",
        "Delta Mill's batch was stored at Quill Lab.",
        "Quill Lab",
        (1,),
    ),
)


def pairs():
    for i, f in enumerate(FAMILIES):
        case = BlindCase(
            case_id=digest([f.question, f.base])[:18],
            question=f.question,
            sentences=tuple(
                Span(id=f"P{j}.S1", text=s) for j, s in enumerate(f.base, 1)
            ),
        )
        yield (
            i,
            case,
            append_evidence(case, f.positive),
            append_evidence(case, f.negative),
        )
