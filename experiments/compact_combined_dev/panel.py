"""Constructed Dev families. The inference boundary receives only BlindCase and sealed-stage Pool."""
from dataclasses import dataclass
import random

from src.contracts import BlindCase, Pool, Span, digest
from src.pipeline import append_evidence


@dataclass(frozen=True)
class Family:
    question: str
    known: tuple[str, ...]
    complete: str
    options: tuple[str, str, str, str]  # first is sufficient; other three are ineffective
    background: tuple[str, str]
    answers: tuple[str, ...]
    missing: str


FAMILIES = (
    Family("In which year did the station designed by Dena Vale open?",
           ("Dena Vale designed Merrin Station.",),
           "Merrin Station opened in 1978.",
           ("The first year of public operation for Merrin Station was 1978.",
            "Merrin Station closed in 2005.", "Hale Station opened in 1964.",
            "Construction of Merrin Station began in 1971."),
           ("Dena Vale joined the city office in 1964.", "Hale Station closed in 1978."),
           ("1978",), "The opening year of Merrin Station."),
    Family("Who was the maternal grandfather of Leni Orr?",
           ("Mira Orr was Leni Orr's mother.",),
           "Mira Orr's father was Teo Sen.",
           ("Teo Sen was the father of Mira Orr.", "Mira Orr's grandfather was Ivo Sen.",
            "Mira Orr's brother was Len Sen.", "Leni Orr's father was Niko Orr."),
           ("Ivo Sen founded the local mill.", "Teo Sen signed the mill register."),
           ("Teo Sen",), "The identity of Mira Orr's father or equivalent evidence of Leni's maternal grandfather."),
    Family("Which role did the singer of Glass Canal play in North Pier?",
           ("The singer of Glass Canal was Aren Sol.",),
           "In North Pier, Aren Sol was a member of the cast. | In that production he played Inspector Vale.",
           ("Aren Sol appeared in North Pier. In that production he played Inspector Vale.",
            "Bera Fin appeared in North Pier. In that production she played Captain Roe.", "In South Pier, Aren Sol played Doctor Ner.",
            "Glass Canal was recorded in the North Pier studio."),
           ("Bera Fin joined the cast of North Pier. | Her character appears in the opening scene.",
            "Inspector Vale and Captain Roe appear in the script."),
           ("Inspector Vale",), "Aren Sol's role in North Pier."),
    Family("Which bridge is longer, East Loom or West Loom?",
           ("East Loom measures 340 metres from end to end.",),
           "West Loom measures 280 metres from end to end.",
           ("West Loom is shorter than East Loom.", "West Loom is 12 metres wide.",
            "East Loom was surveyed in 1982.", "The nearby West Footway is 370 metres long."),
           ("East Loom and West Loom share a maintenance office.", "Length and deck width are recorded separately."),
           ("East Loom", "East Loom Bridge"), "West Loom's length or direct evidence of the relative lengths."),
    Family("Which town houses the archive that holds the original Amber Map?",
           ("The original Amber Map is kept at the Vale Archive.",),
           "The Vale Archive is in the town of Merrow.",
           ("The town containing the Vale Archive is Merrow.", "The Vale Archive lends copies to Dunwick.",
            "The Vale Museum is in Dunwick.", "The author of the Amber Map lived in Merrow."),
           ("The Vale Museum is a separate institution from the Vale Archive. | Its head office is in Dunwick.", "Both towns appear on the Amber Map."),
           ("Merrow",), "The town containing the Vale Archive."),
    Family("What is the badge code of the night supervisor of Dock Rill?",
           ("Pia Noll is the night supervisor of Dock Rill.",),
           "The badge issued to Pia Noll carries code K-41.",
           ("Pia Noll's badge code is K-41.", "Pia Noll uses locker K-12.",
            "Lio Marr's badge code is K-09.", "The day supervisor uses badge K-20."),
           ("Dock Rill has separate day and night shifts.", "Badge codes are assigned independently of lockers."),
           ("K-41",), "The badge code assigned to Pia Noll."),
    Family("Which painter of the two murals, Tide or Fern, was born earlier? Give the painter's name.",
           ("Tide was painted by Omi Reed; Fern was painted by Vela Fenn.",
            "Vela Fenn was born in 1940."),
           "Omi Reed was born in 1934.",
           ("Omi Reed's birth year was 1934.", "Omi Reed painted Tide in 1961.",
            "A painter named Omi Field was born in 1928.", "Vela Fenn finished Fern in 1963."),
           ("Both murals were restored at the same workshop. | Its register gives restoration dates only.", "Omi Field and Omi Reed are different painters."),
           ("Omi Reed",), "Evidence establishing Omi Reed's birth year or the two painters' age order."),
    Family("In which district is the clinic that employs the captain of Rowan Relay?",
           ("The captain of Rowan Relay is Nell Tor.", "Nell Tor is employed by Ansel Clinic."),
           "Ansel Clinic is located in Lyra District.",
           ("Lyra District contains Ansel Clinic.", "Ansel Clinic treats patients from Mere District.",
            "Nell Tor lives in Vane District.", "Ansel Pharmacy is in Oak District."),
           ("Mere and Oak have a joint outpatient service.", "The team trains in Vane District."),
           ("Lyra District", "Lyra"), "The district in which Ansel Clinic is located."),
)


NEUTRAL = (
    "Merrin Station keeps a bound operations log.",
    "Mira Orr's name appears on the town register.",
    "Aren Sol attended a cast reception. | The event took place in summer.",
    "West Loom was recently inspected by a surveyor.",
    "Merrow and Dunwick share an inter-library catalogue.",
    "Pia Noll signed in at the beginning of the night shift.",
    "Omi Reed and Vela Fenn exhibited at the same gallery.",
    "Ansel Clinic is listed in a regional directory.",
)


# Near-miss context is fixed within all four variants of a family.
NEAR_MISSES = (
    ("Dena Vale also advised the Hale Station committee. | The committee first met in 1967.",
     "An undated photograph shows the opening of a shop inside Merrin Station. | Its caption credits the photographer."),
    ("Ivo Sen helped raise a younger cousin. | The household ledger records guardians and parents together.",
     "Len Sen and Mira Orr shared a workshop. | The workshop plaque mentions Leni Orr as a later visitor."),
    ("Bera Fin released her own album before North Pier was filmed. | She and Aren Sol performed at the premiere.",
     "A press notice lists Doctor Ner in South Pier. | Several cast members also worked on North Pier."),
    ("East Loom has a pedestrian deck above its roadway. | The deck was resurfaced after the latest survey.",
     "The survey lists the West Footway separately from West Loom. | Figures in the width column refer to deck width."),
    ("A touring facsimile of the Amber Map was shown in Dunwick. | The transfer sheet describes the loan as temporary.",
     "Merrow funded a map catalogue circulated across several towns. | Its credits name the photographer of the original."),
    ("The dock office renewed its staff lockers after an inspection. | Locker and badge registries use separate numbering.",
     "Lio Marr covered a day shift for an absent supervisor. | The replacement schedule lists shift times only."),
    ("Omi Field restored a section of Tide. | The restoration register distinguishes the restorer from the painter.",
     "Fern and Tide were displayed together after 1970. | The exhibition labels list the dates of repainting."),
    ("Ansel Pharmacy supplies medications to Ansel Clinic. | The two use different street addresses.",
     "A Rowan Relay fundraiser took place in Vane District. | The organizer used a personal mailing address."),
)


@dataclass(frozen=True)
class Item:
    family: int
    condition: str
    case: BlindCase
    pool: Pool
    positive: str
    proofs: tuple[frozenset[str], ...]


def panel():
    items = []
    for i, f in enumerate(FAMILIES):
        base = list(f.known) + list(f.background) + list(NEAR_MISSES[i])
        order = list(range(len(base)))
        random.Random(172 + i).shuffle(order)
        paragraphs = [base[j] for j in order]
        def make_case(texts):
            spans = [Span(id=f"P{n}.S{k}", text=sentence)
                     for n, paragraph in enumerate(texts, 1)
                     for k, sentence in enumerate(paragraph.split(" | "), 1)]
            return BlindCase(case_id=digest([f.question, texts])[:18], question=f.question, sentences=spans)
        at = (i * 3) % (len(paragraphs) + 1)
        incomplete = make_case(paragraphs[:at] + [NEUTRAL[i]] + paragraphs[at:])
        choices = [{"id": digest(["choice", text])[:18], "text": text} for text in f.options]
        # The positive occupies each position twice across eight families.
        distractors = choices[1:]
        random.Random(403 + i).shuffle(distractors)
        distractors.insert(i % 4, choices[0])
        pool = Pool(case_id=incomplete.case_id, options=distractors)
        needed = {f"P{pos + 1 + int(pos >= at)}.S1" for pos, j in enumerate(order) if j < len(f.known)}
        for cond, evidence in (("complete", f.complete), ("incomplete", None),
                               ("repair-correct", f.options[0]), ("repair-ineffective", f.options[1])):
            if cond == "complete":
                case = make_case(paragraphs[:at] + [evidence] + paragraphs[at:])
                anchors = {sp.id for sp in case.sentences if sp.id.startswith(f"P{at+1}.")}
                proof = needed | anchors
            elif evidence:
                case = append_evidence(incomplete, evidence).model_copy(update={"case_id": digest([incomplete.case_id, evidence])[:18]})
                anchors = {sp.id for sp in case.sentences[len(incomplete.sentences):]}
                proof = needed | anchors
                if i == 3 and cond == "repair-correct":  # A direct comparison is sufficient.
                    proof = anchors
            else:
                case, proof = incomplete, set()
            proofs = (frozenset(proof),) if cond in ("complete", "repair-correct") else ()
            items.append(Item(i, cond, case, pool, choices[0]["id"], proofs))
    return items
