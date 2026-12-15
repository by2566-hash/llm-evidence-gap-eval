"""Experimental reader, local evidence auditor, and one bounded full-context recovery."""
import re
from typing import Literal

from pydantic import Field
from src.contracts import Diagnosis, SpanID, Strict, Text, digest
from src.pipeline import typed


class Requirement(Strict):
    subject: Text
    relation: Text
    value: Text | None
    parents: list[int]
    status: Literal["supported", "open", "conflict"]
    spans: list[SpanID]


class Draft(Strict):
    rows: list[Requirement] = Field(min_length=1, max_length=12)
    root: int
    result_type: Literal["text", "year", "date", "number"]
    possible_alternative: bool
    diagnosis: Diagnosis


class Audit(Strict):
    verdict: Literal["supported", "wrong_binding", "need_context"]
    span: SpanID | None
    anchor: Text | None


READER = """Read the question and evidence once. Write the shortest chain sufficient for the
requested answer; a single direct statement or a valid inferred chain can suffice. Each row
names a subject, relation, value if known, status, span IDs and zero-based parents (earlier
rows only). Root is the row that supplies the requested value. Do not require another step
beyond it. Mark possible_alternative true only if you saw a concrete alternative proof or
conflict worth checking. Provide a short diagnosis. On ANSWER cite the proof and supply the
requested value. On ABSTAIN give gap_detail: known facts with citations, missing_relation,
evidence_needed. Include all known-fact span IDs in diagnosis.citations. Never invent facts."""
AUDIT = """Independently check the proposed answer using the supplied paragraphs. Does the
chain answer exactly the question? Locate the decisive value or its equivalent and verify
its entity, relation, scope and upstream bindings. Check every necessary step; a word match
alone does not suffice. A valid inference across sentences is allowed. If supported, return
one decisive span and a short exact anchor from that span. For wrong_binding or need_context
set span and anchor to null. A missing paragraph cannot establish global insufficiency."""
RECOVER = """Decide independently from the full context. Check the focused relation and
any equivalent path. Answer if the requested conclusion follows, including through several
facts. Otherwise identify only the missing necessary evidence. Cite existing span IDs."""


def inspect_draft(draft, case):
    d = draft.diagnosis.check(case)
    if d.decision == "ABSTAIN" and d.gap_detail is None:
        raise ValueError("Missing gap detail")
    if not 0 <= draft.root < len(draft.rows):
        raise ValueError("Root outside the proposed chain")
    ids = set(case.texts())
    for i, row in enumerate(draft.rows):
        if any(parent < 0 or parent >= i for parent in row.parents):
            raise ValueError("Invalid upstream dependency")
        if set(row.spans) - ids or (row.status == "supported" and (not row.spans or not row.value)):
            raise ValueError("Invalid evidence binding")
    active = {draft.root}
    for i in reversed(range(draft.root + 1)):
        if i in active:
            active.update(draft.rows[i].parents)
    root = draft.rows[draft.root]
    supported = all(draft.rows[i].status == "supported" for i in active)
    if d.decision == "ABSTAIN":
        # An open row outside a complete route cannot decide the question.
        return "full" if supported or draft.possible_alternative else "seal", active
    numeric_mismatch = draft.result_type in ("number", "date") and not re.search(r"\d", d.answer)
    year_mismatch = draft.result_type == "year" and not re.search(r"(?<!\d)\d{4}(?!\d)", d.answer)
    if not supported or root.value != d.answer or numeric_mismatch or year_mismatch:
        return "full", active
    return "local", active


async def run(model, case, trace):
    draft = await typed(model, "compact_reader", READER, case.visible(), Draft)
    route, active = inspect_draft(draft, case)
    trace.update(reader=draft.model_dump(mode="json"), routes=[route])
    d = draft.diagnosis
    focus = draft.rows[draft.root]
    if route == "local":
        ids = set(d.citations).union(*(draft.rows[i].spans for i in active))
        paragraphs = {s.split(".")[0] for s in ids}
        local = {s.id: s.text for s in case.sentences if s.id.split(".")[0] in paragraphs}
        payload = {"question": case.question, "candidate": d.answer, "root": draft.root,
                   "chain": [{"index": i, **draft.rows[i].model_dump(exclude={"status"})}
                             for i in sorted(active)], "paragraph_spans": local}
        audit = await typed(model, "compact_local", AUDIT, payload, Audit)
        if audit.verdict == "supported":
            if audit.span not in local or not audit.anchor or audit.anchor not in local[audit.span]:
                raise ValueError("Ungrounded auditor anchor")
            evidence = ids | {audit.span}
            d = d.model_copy(update={"citations": tuple(s.id for s in case.sentences if s.id in evidence)})
        elif audit.span is not None or audit.anchor is not None:
            raise ValueError("Unexpected anchor on unresolved audit")
        trace.update(audit=audit.model_dump(mode="json"), local_spans=len(local),
                     visible_spans=len(case.sentences))
        if audit.verdict != "supported":
            route = "full"
            trace["routes"].append(route)
    if route == "full":
        d = await typed(model, "compact_recovery", RECOVER,
                        {**case.visible(), "focus": {"subject": focus.subject, "relation": focus.relation}},
                        Diagnosis)
    key = digest(["compact_dev", digest(case), model.config.model, model.config.thinking])
    model.ledger.seal(key, case, "compact", d)
    return key, d
