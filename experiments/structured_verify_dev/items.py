"""Authored paired Dev challenges. Only BlindCase.visible() is sent to the model."""
from dataclasses import dataclass
import random

from src.contracts import BlindCase, Span, digest


@dataclass(frozen=True)
class Family:
    question: str
    common: tuple
    decisive: str
    control: str
    aliases: tuple
    proof: tuple  # common, followed by the variant span; zero-based original indices
    missing: str


FAMILIES = (
    Family("Who illustrated the first edition of The Amber Quay?", (
        "The Amber Quay first appeared as the title Tide Almanac.",
        "Rena Sull illustrated the second edition of Tide Almanac.",
        "Milo Penn edited the first edition of Tide Almanac."),
        "Ina Rook illustrated the first edition of Tide Almanac.",
        "Ina Rook promoted the first edition of Tide Almanac.", ("Ina Rook",), (0,3),
        "The first edition's illustrator, with the title alias resolved."),
    Family("Which depot had the shorter delivery time, Flint or Mere?", (
        "A Flint delivery took 48 minutes in the paired trial.",
        "Mere's departure was logged earlier than Flint's.",
        "The Mere crew loaded fewer crates than the Flint crew."),
        "In that trial, Mere's delivery took longer than Flint's.",
        "In that trial, Mere's loading took longer than Flint's.", ("Flint","Flint depot"), (3,),
        "A comparable Mere delivery duration or direct delivery-time ordering."),
    Family("Who was the father of the mother of Tavi Noll?", (
        "Eda Noll was Tavi Noll's mother.", "Emil Dorn was Eda Noll's grandfather.",
        "Rivo Lell was Tavi Noll's father."),
        "Perr Venn was Eda Noll's father.", "Perr Venn was Eda Noll's uncle.",
        ("Perr Venn",), (0,3), "Eda Noll's father or an equivalent direct statement."),
    Family("Which tunnel carried more passengers per train in the trial, Sorrel or Lime?", (
        "Sorrel carried 60 passengers on three trains in the trial.",
        "Lime carried 84 passengers in the same trial.", "Lime ran six trains in the following trial."),
        "Four trains served Lime in the trial in question.",
        "Four platforms served Lime in the trial in question.", ("Lime","Lime tunnel"), (0,1,3),
        "Lime's train count for the named trial or an equivalent rate comparison."),
    Family("Who held the Salt Bureau seal at noon on 8 May?", (
        "Kira Vos held the Salt Bureau seal until she handed it to Daro Tern.",
        "Kira Vos handed the archive key to Daro Tern on 6 May.",
        "The seal passed directly between those two holders; there were no other transfers that week."),
        "The handover of the seal took place on 9 May.",
        "The handover of the guest list took place on 9 May.", ("Kira Vos",), (0,2,3),
        "The timing of the seal transfer or a record naming the holder at noon on 8 May."),
    Family("Which bay's sensor recorded the higher peak pressure, Alto or Birch?", (
        "Alto's peak pressure during the test was 90 kPa.",
        "Birch reported a mean pressure of 80 kPa during the test.",
        "Both sensors used the same calibration standard."),
        "Birch's peak pressure during that test was 0.11 MPa.",
        "Birch's pressure sensor was rated for up to 0.11 MPa.", ("Birch","Birch bay"), (0,3),
        "Birch's observed peak during the same test or an equivalent peak comparison."),
    Family("Which workshop made the lens fitted to the Narra scope?", (
        "Lens L9 replaced lens H2 in the Narra scope, and L9 remains fitted.",
        "Orrel Works made lens H2.", "Belin Works shipped lenses to the Narra depot."),
        "Lens L9 was manufactured by Varo Works.", "Lens L9 was polished by Varo Works.",
        ("Varo Works",), (0,3), "The maker of L9 or evidence directly identifying the fitted lens's maker."),
    Family("Was Reed Mill eligible for the Copper Grant on the given figures?", (
        "Copper Grant eligibility required both a workforce below 20 and turnover below 50,000 crowns.",
        "Reed Mill employed 12 people.", "Reed Mill's profit was 42,000 crowns."),
        "Reed Mill's turnover was 52,000 crowns.", "Reed Mill's equipment cost 52,000 crowns.",
        ("no","ineligible","not eligible"), (0,3), "Turnover relative to the cutoff or another conclusive eligibility fact."),
    Family("Which language did the presenter of Harbor Hour use in the recorded interview?", (
        "Harbor Hour was presented by Eli Kern.", "Eli Kern edited a book written in Valean.",
        "The recorded interview was later translated into Valean."),
        "Eli Kern spoke Oric in the recorded interview.", "Eli Kern taught Oric before the recorded interview.",
        ("Oric",), (0,3), "The language used by Eli Kern during that interview."),
    Family("Was parcel Q cleared before parcel M?", (
        "Parcel M was cleared at 15:10 on the inspection day.",
        "Parcel Q arrived at 14:20 on the same day.", "Both parcels were inspected in the same time zone."),
        "Parcel Q cleared inspection after M on that day.",
        "Parcel Q left the depot after M on that day.", ("no","after M"), (3,),
        "Q's relative clearance time, a comparable timestamp, or other evidence that determines clearance order."),
    Family("Who appointed the chair of the Neris board in 2018?", (
        "The 2018 chair of the Neris board was Lora Fen.", "The Neris board elected its secretary in 2018.",
        "Veda Linn nominated Lora Fen for the chair in 2018."),
        "The 2018 instrument appointing Lora Fen as Neris chair names Pavo Ren as the appointing officer.",
        "The 2018 instrument appointing Lora Fen as Neris chair names Pavo Ren as the recording officer.",
        ("Pavo Ren",), (3,), "The appointing authority for the 2018 chair."),
    Family("Which boat finished first in the initial heat, Oriel or Cairn?", (
        "The initial heat and the final heat had separate results.", "Cairn beat Oriel in the final heat.",
        "The initial heat included only Oriel and Cairn and did not finish in a tie."),
        "Cairn was the runner-up in the initial heat.", "Cairn was the favorite in the initial heat.",
        ("Oriel",), (2,3), "Their finishing order in the initial heat or an equivalent placing."),
)


def panel():
    items = []
    for i, family in enumerate(FAMILIES):
        order = list(range(len(family.common) + 1))
        random.Random(3217 + i).shuffle(order)
        reference_ids = sorted(f"P{order.index(j)+1}.S1" for j in family.proof)
        for sufficient in (False, True):
            texts = (*family.common, family.decisive if sufficient else family.control)
            cid = digest([family.question, texts])[:18]
            case = BlindCase(case_id=cid, question=family.question, sentences=tuple(
                Span(id=f"P{k}.S1", text=texts[j]) for k,j in enumerate(order, 1)))
            items.append((i, sufficient, case, reference_ids if sufficient else []))
    return items
