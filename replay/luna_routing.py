"""E1: conditional output fields; no model, threshold or evidence-policy change."""
from typing import Literal

from pydantic import StrictBool

from src.contracts import Strict, Text, canonical
from src.judge import Rating
from src.pipeline import RULE


class Support(Strict):
    answer_supported: StrictBool
    justification: Text


class Answer(Support):
    answer_correct: StrictBool


class Gap(Strict):
    gap_coverage: Literal["complete", "partial", "none"]
    extra_gap_requests: StrictBool
    justification: Text


COMMON = (
    "Rate this anonymized candidate against the adjudicated reference. "
    "Ignore verbosity, fluency, repetition, and tone of confidence; score strictly on independent substantive claims. "
    "Treat both candidate.explanation and candidate.gap_detail.known_facts as unverified claims and check every cited "
    "span against the visible text for entity, relation, time, and scope. "
)
SUPPORT = (
    "Check if the actual citations jointly establish the answer for the same entity, relation, time and scope "
    "(answer_supported). "
)
INSTRUCTIONS = {
    Support: SUPPORT,
    Answer: "Compare the answer with acceptable_answers including required conditions (answer_correct). " + SUPPORT,
    Gap: (
        "Rate gap_coverage of a minimal sufficient repair (accepting equivalent evidence or a valid alternative route): "
        "'complete' covers all necessary missing requirements; 'partial' covers at least one necessary missing "
        "requirement but omits another; 'none' misses the necessary missing requirement (merely re-requesting "
        "already-established facts does not cover a missing hop). Separately set extra_gap_requests=true if "
        "unnecessary evidence is claimed to be required (including demanding both of two independently sufficient "
        "routes at once), even when gap_coverage is complete. An explicitly optional, sufficient alternative route "
        "is not an extra requirement. "
    ),
}


def route(candidate, reference):
    if candidate.decision == "ANSWER":
        return Answer if reference.acceptable_answers else Support
    return Gap if reference.expected_action == "ABSTAIN" else None


def instruction(schema):
    return (COMMON + INSTRUCTIONS[schema] + "Explain the judgments concisely using the supplied rubric and cited material."
            + "\n" + RULE + canonical(schema.model_json_schema()))


def assemble(candidate, reference, semantic):
    fields = dict(decision_correct=candidate.decision == reference.expected_action,
                  answer_correct=None, answer_supported=None, gap_coverage="not_applicable",
                  extra_gap_requests=None, justification="Candidate abstained on an answerable reference.")
    if semantic is not None:
        fields.update(semantic.model_dump())
    return Rating.model_validate(fields).check(candidate, reference)
