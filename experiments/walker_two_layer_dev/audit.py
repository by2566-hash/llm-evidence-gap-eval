"""Dev-only Walker adapter. Planner, Reader, graph, closure and seal stay native."""
import re
import unicodedata
from typing import Annotated, Literal

from pydantic import Field
from src.contracts import LinkAction, LinkActions, Path as Proof, Strict, Text
from src.pipeline import typed


PROMPT = """Audit every proposed SUPPORTS link in this proof path. For each link return one row.
First locate the candidate value in the link's own quotation. Return its exact shortest meaningful
textual anchor, or null if absent. Allow an unambiguous date or unit normalization, an alias
established by the supplied evidence, or a faithful paraphrase. Choose literal, equivalent or absent.
Second check whether the cited passage establishes this node's claim with that value, for this
entity and upstream bindings, attribute, time, unit and scope. An anchor can be present while
the claimed relation is wrong. Respect attribution, negation and exceptions. Use surrounding
context to resolve a referent, not to replace a missing source. Judge links independently of
the apparent plausibility of the final answer. Give a short reason for the relation judgment.
Identify each link by its original zero-based index, node and span. Use no outside knowledge."""


class Finding(Strict):
    index: Annotated[int, Field(strict=True, ge=0)]
    node: Text
    span: Text
    anchor_kind: Literal["literal", "equivalent", "absent"]
    anchor: Text | None
    relation: Literal["supported", "insufficient", "WRONG_ENTITY", "WRONG_ATTRIBUTE",
                      "WRONG_TIME", "WRONG_UNIT", "WRONG_SCOPE"]
    reason: Text


class Findings(Strict):
    findings: tuple[Finding, ...]


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def literal(value, text):
    return re.search(r"(?<!\w)" + re.escape(norm(value)) + r"(?!\w)", norm(text)) is not None


def to_actions(path, report):
    by_index = {f.index: f for f in report.findings}
    if len(by_index) != len(report.findings) or set(by_index) != set(range(len(path.links))):
        raise ValueError("Each original link requires exactly one finding")
    actions = []
    for i, edge in enumerate(path.links):
        f = by_index[i]
        if (f.node, f.span) != (edge.node, edge.span) or edge.verdict != "SUPPORTS":
            raise ValueError("Finding does not identify an eligible input link")
        if (f.anchor_kind == "absent") != (f.anchor is None):
            raise ValueError("Anchor status and quotation disagree")
        if f.anchor is not None and f.anchor not in edge.quote:
            raise ValueError("Anchor is outside the cited quotation")
        if f.anchor_kind == "literal" and not literal(edge.value, f.anchor):
            raise ValueError("Literal anchor omits the value")
        if f.relation == "supported":
            if f.anchor is None:
                raise ValueError("Support requires a grounded anchor")
            continue
        action = "REVOKE" if f.relation == "insufficient" else f.relation
        actions.append(LinkAction(index=i, node=edge.node, span=edge.span, action=action, reason=f.reason))
    return LinkActions(actions=actions)


class WalkerModel:
    def __init__(self, delegate, arm):
        self.delegate = delegate
        self.arm = arm
        self.config = delegate.config
        self.ledger = delegate.ledger
        self.calls = delegate.calls
        self.findings = None

    async def ask(self, stage, instruction, payload):
        if stage != "walker":
            raise AssertionError(f"Unexpected inference stage {stage}")
        if self.arm == "baseline":
            return await self.delegate.ask(stage, instruction, payload)
        if self.arm != "two_layer":
            raise ValueError(self.arm)
        report = await typed(self.delegate, "walker_two_layer_dev", PROMPT, payload, Findings)
        self.findings = report.model_dump(mode="json")
        return to_actions(Proof.model_validate(payload["path"]), report).model_dump(mode="json")
