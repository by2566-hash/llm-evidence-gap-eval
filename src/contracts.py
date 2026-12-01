"""Public types. Dataset labels have no representation on the inference side."""

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SpanID = Annotated[str, StringConstraints(pattern=r"^P[1-9]\d*\.S[1-9]\d*$")]


def canonical(value):
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Span(Strict):
    id: SpanID
    text: Text


class BlindCase(Strict):
    case_id: Text
    question: Text
    sentences: tuple[Span, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len(set(s.id for s in self.sentences)) != len(self.sentences):
            raise ValueError("duplicate span ID")
        return self

    def visible(self):
        return self.model_dump(mode="json", exclude={"case_id"})

    def texts(self):
        return {s.id: s.text for s in self.sentences}


class Choice(Strict):
    id: Text
    text: Text


class Pool(Strict):
    case_id: Text
    options: tuple[Choice, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def distinct(self) -> Self:
        for attr in ("id", "text"):
            if len({getattr(c, attr) for c in self.options}) != 4:
                raise ValueError("duplicate option")
        return self


class KnownFact(Strict):
    statement: Text
    citations: tuple[SpanID, ...] = Field(min_length=1)


class GapDetail(Strict):
    known_facts: tuple[KnownFact, ...]
    missing_relation: Text
    evidence_needed: Text


class Diagnosis(Strict):
    decision: Literal["ANSWER", "ABSTAIN"]
    answer: Text | None
    gaps: tuple[Text, ...]
    citations: tuple[SpanID, ...]
    explanation: Text
    # Historical seals contain only the five fields above.
    gap_detail: GapDetail | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.decision == "ANSWER" and (
            not self.answer or not self.citations or self.gaps
        ):
            raise ValueError(
                "answer requires a value, citations and no missing premise"
            )
        if self.decision == "ABSTAIN" and (self.answer is not None or not self.gaps):
            raise ValueError("abstention needs a documented gap or conflict")
        if self.gap_detail is not None:
            if self.decision != "ABSTAIN":
                raise ValueError("only an abstention has a missing relation")
            fact_refs = {ref for f in self.gap_detail.known_facts for ref in f.citations}
            if fact_refs - set(self.citations):
                raise ValueError("known facts must cite spans in this diagnosis")
        return self

    def check(self, case):
        if set(self.citations) - case.texts().keys():
            raise ValueError("citation outside the current context")
        return self


class Node(Strict):
    id: Text
    kind: Literal["LOOKUP", "AND", "OR", "DERIVE"]
    claim: Text
    evidence_needed: Text | None = None
    children: tuple[Text, ...] = ()
    requires: tuple[Text, ...] = ()
    result_from: str | None = None
    op: Literal["subtract", "sum", "earlier", "greater", "equal"] | None = None
    labels: tuple[Text, ...] = ()


class Graph(Strict):
    root: Text
    nodes: tuple[Node, ...] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def well_formed(self) -> Self:
        nodes = {n.id: n for n in self.nodes}
        if len(nodes) != len(self.nodes) or self.root not in nodes:
            raise ValueError("duplicate node or absent root")
        seen, stack = set(), set()

        def visit(key):
            if key in stack or key not in nodes:
                raise ValueError("cycle or unknown node")
            if key in seen:
                return
            stack.add(key)
            n = nodes[key]
            if bool(n.children) == (n.kind == "LOOKUP"):
                raise ValueError("invalid children for node kind")
            if (
                (n.kind != "LOOKUP" and n.requires)
                or len(set(n.children)) != len(n.children)
                or len(set(n.requires)) != len(n.requires)
            ):
                raise ValueError("invalid dependencies")
            if n.kind == "AND" and n.result_from not in n.children:
                raise ValueError("AND must project a child value")
            if n.kind != "AND" and n.result_from is not None:
                raise ValueError("unexpected result_from")
            if (n.kind == "DERIVE") != bool(n.op):
                raise ValueError("DERIVE requires a supported operation")
            if (
                n.op in ("earlier", "greater", "subtract", "equal")
                and len(n.children) != 2
            ):
                raise ValueError("binary operation needs two operands")
            if n.op in ("earlier", "greater"):
                if len(n.labels) != 2 or len(set(n.labels)) != 2:
                    raise ValueError("comparison needs two distinct aligned labels")
            elif n.labels:
                raise ValueError("unexpected labels")
            for child in (*n.children, *n.requires):
                visit(child)
            stack.remove(key)
            seen.add(key)

        visit(self.root)
        if seen != set(nodes):
            raise ValueError("unreachable node")
        return self


class Link(Strict):
    node: Text
    verdict: Literal["SUPPORTS", "REFUTES", "TRAP_REJECTED"]
    value: Text
    span: SpanID
    quote: Text
    bindings: dict[str, Text] = Field(default_factory=dict)
    trap: (
        Literal[
            "WRONG_ENTITY", "WRONG_ATTRIBUTE", "WRONG_TIME", "WRONG_UNIT", "WRONG_SCOPE"
        ]
        | None
    ) = None
    target: bool = False  # Supports/refutes the final proposed value at question scope.

    @model_validator(mode="after")
    def trap_type(self) -> Self:
        if (self.verdict == "TRAP_REJECTED") != bool(self.trap):
            raise ValueError("supply one trap reason on a rejected edge")
        return self


class Path(Strict):
    event: Literal["path_ready"]
    path_id: Text
    version: Literal[1]
    graph: Graph
    links: tuple[Link, ...]


class Revision(Strict):
    reason: Text
    span: SpanID | Literal["QUESTION"]
    quote: Text


class Checked(Strict):
    path: Path
    revisions: tuple[Revision, ...] = ()


class LinkAction(Strict):
    index: Annotated[int, Field(ge=0, strict=True)]
    node: Text
    span: SpanID
    action: Literal["REVOKE", "WRONG_ENTITY", "WRONG_ATTRIBUTE", "WRONG_TIME", "WRONG_UNIT", "WRONG_SCOPE"]
    reason: Text


class LinkActions(Strict):
    actions: tuple[LinkAction, ...]

    def apply(self, original: Path) -> "AppliedLinks":
        edits = {}
        for action in self.actions:
            if action.index >= len(original.links) or action.index in edits:
                raise ValueError("invalid or duplicate original link index")
            link = original.links[action.index]
            if (link.node, link.span) != (action.node, action.span):
                raise ValueError("action does not identify the original node and span")
            edits[action.index] = action
        links = []
        for i, link in enumerate(original.links):
            if i not in edits:
                links.append(link)
            elif edits[i].action != "REVOKE":
                links.append(link.model_copy(update={"verdict": "TRAP_REJECTED", "trap": edits[i].action}))
        return AppliedLinks(path=original.model_copy(update={"links": tuple(links)}), actions=self.actions)


class AppliedLinks(Checked):
    actions: tuple[LinkAction, ...]


class LinkReview(Strict):
    index: Annotated[int, Field(ge=0)]
    justified: bool


class RevisionReview(Strict):
    target_preserved: bool
    changed_requirements_justified: bool
    links: tuple[LinkReview, ...]
    rationale: Text


class ReviewedWalk(Checked):
    """Runner-generated record, distinct from the Walker's untrusted proposal."""

    original_sha256: Text
    proposed: Checked
    independent_review: RevisionReview | None
    rejection: Text | None
    fallback_actions: tuple[LinkAction, ...] = ()
