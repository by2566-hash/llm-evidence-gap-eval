"""Isolated scoring seam. Call after the two reviewers supply adjudicated references."""

from typing import Literal

from .contracts import Diagnosis, Strict, Text
from .model import Config, Model
from .pipeline import typed

JUDGE = Config(
    model="gpt-4o-2024-11-20",
    release_tag="gpt-4o-2024-11-20",
    base_url="https://api.openai.com/v1",
    key_env="OPENAI_API_KEY",
    thinking=None,
    max_tokens=1000,
)


class Reference(Strict):
    expected_action: Literal["ANSWER", "ABSTAIN"]
    acceptable_answers: tuple[str, ...]
    missing_requirements: tuple[str, ...]
    evidence_rubric: Text


class Rating(Strict):
    decision_correct: bool
    answer_correct: bool | None
    answer_supported: bool | None
    gap_coverage: Literal["complete", "partial", "none", "not_applicable"]
    extra_gap_requests: bool | None
    justification: Text

    def check(self, diagnosis: Diagnosis, reference: Reference):
        answering = diagnosis.decision == "ANSWER"
        if self.decision_correct != (diagnosis.decision == reference.expected_action):
            raise ValueError(
                "judge decision correctness disagrees with the reference action"
            )
        if (self.answer_correct is not None) != (
            answering and bool(reference.acceptable_answers)
        ):
            raise ValueError(
                "answer correctness applies to answers with a reference value"
            )
        if (self.answer_supported is not None) != answering:
            raise ValueError("evidence support applies to actual answers")
        gap_applicable = not answering and reference.expected_action == "ABSTAIN"
        if (self.gap_coverage != "not_applicable") != gap_applicable:
            raise ValueError(
                "gap coverage applies to abstentions on insufficient contexts"
            )
        if (self.extra_gap_requests is not None) != gap_applicable:
            raise ValueError(
                "extra gap requests must be rated when gap coverage applies"
            )
        return self


async def rate(
    ledger, case, diagnosis: Diagnosis, reference: Reference, transport=None
):
    diagnosis.check(case)
    model = Model(ledger, JUDGE, transport)
    result = await typed(
        model,
        "judge",
        "Rate this anonymized candidate against the adjudicated reference. "
        "decision_correct is equality of candidate.decision and reference.expected_action. "
        "On an ANSWER, compare the answer with acceptable_answers including required conditions "
        "(answer_correct=null if no reference answers); independently check if the actual "
        "citations jointly establish the answer for the same entity, relation, time and scope "
        "(answer_supported). On ABSTAIN both answer fields are null. For an abstention on "
        "a reference ABSTAIN, assess coverage of a minimal sufficient repair, accepting "
        "equivalent evidence or a valid alternative route. Separately set extra_gap_requests "
        "if unnecessary evidence is claimed to be required, even when coverage is complete. "
        "An explicitly optional, sufficient alternative is not an extra requirement. "
        "Otherwise gap_coverage=not_applicable and extra_gap_requests=null. "
        "Explain the judgments using the supplied rubric and cited material.",
        {
            **case.visible(),
            "candidate": diagnosis.model_dump(mode="json"),
            "reference": reference.model_dump(mode="json"),
        },
        Rating,
    )
    return result.check(diagnosis, reference), model.calls
