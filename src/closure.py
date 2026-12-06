from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from datetime import date
import re

from .contracts import Diagnosis
from .gap_report import describe_gap


def norm(value):
    return " ".join(value.casefold().split())


def unique(items):
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True)
class State:
    status: str
    value: str | None = None
    spans: tuple = ()
    gaps: tuple = ()


MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def parse_date_parts(value: str) -> tuple[int, int | None, int | None] | None:
    text = " ".join(value.strip().split())
    if m := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        date(y, mo, d)
        return (y, mo, d)
    if m := re.fullmatch(r"(\d{1,2})\s+([A-Za-z]+)\.?\s*,?\s*(\d{4})", text):
        mo = MONTHS.get(m.group(2).casefold())
        if mo is not None:
            y, d = int(m.group(3)), int(m.group(1))
            date(y, mo, d)
            return (y, mo, d)
    if m := re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", text):
        mo = MONTHS.get(m.group(1).casefold())
        if mo is not None:
            y, d = int(m.group(3)), int(m.group(2))
            date(y, mo, d)
            return (y, mo, d)
    if m := re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{4})", text):
        mo = MONTHS.get(m.group(1).casefold())
        if mo is not None:
            return (int(m.group(2)), mo, None)
    if m := re.fullmatch(r"(\d{4})", text):
        return (int(m.group(1)), None, None)
    return None


def compare_dates(
    a: tuple[int, int | None, int | None], b: tuple[int, int | None, int | None]
) -> int | None:
    if a[0] != b[0]:
        return -1 if a[0] < b[0] else 1
    if a[1] is None or b[1] is None:
        return None
    if a[1] != b[1]:
        return -1 if a[1] < b[1] else 1
    if a[2] is None or b[2] is None:
        return None
    if a[2] != b[2]:
        return -1 if a[2] < b[2] else 1
    return 0


def derive(node, values):
    try:
        parsed_dates = [parse_date_parts(v) for v in values]
    except ValueError:
        parsed_dates = [None for _ in values]
    if node.op == "equal":
        if (
            len(parsed_dates) == 2
            and all(p is not None and p[2] is not None for p in parsed_dates)
        ):
            return str(parsed_dates[0] == parsed_dates[1]).lower()
        return str(norm(values[0]) == norm(values[1])).lower()
    try:
        if node.op in ("earlier", "greater") and len(parsed_dates) == 2 and all(
            p is not None for p in parsed_dates
        ):
            # Only treat pure 4-digit strings as dates if at least one has a month/day,
            # otherwise fall through to numeric comparison (which gives identical ordering).
            if any(p[1] is not None for p in parsed_dates):
                cmp = compare_dates(parsed_dates[0], parsed_dates[1])
                if cmp is None or cmp == 0:
                    return None
                pick_first = (cmp < 0) if node.op == "earlier" else (cmp > 0)
                return node.labels[0 if pick_first else 1]
        if not all(
            re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", v)
            for v in values
        ):
            return None
        numbers = [Decimal(v.replace(",", "")) for v in values]
        if not all(n.is_finite() for n in numbers):
            return None
        if node.op == "sum":
            return format(sum(numbers), "f")
        if node.op == "subtract":
            return format(numbers[0] - numbers[1], "f")
        if numbers[0] != numbers[1]:
            index = numbers.index((min if node.op == "earlier" else max)(numbers))
            return node.labels[index]
    except (InvalidOperation, ValueError, ArithmeticError):
        pass
    return None


def evaluate(case, path):
    nodes = {n.id: n for n in path.graph.nodes}
    texts = case.texts()
    edges = {key: [] for key in nodes}
    for e in path.links:
        if (
            e.node not in nodes
            or nodes[e.node].kind != "LOOKUP"
            or e.quote not in texts.get(e.span, "")
        ):
            raise ValueError("invalid leaf or ungrounded quotation")
        if set(e.bindings) != set(nodes[e.node].requires):
            raise ValueError(
                f"edge needs the exact upstream binding keys for {e.node}: "
                f"expected {sorted(nodes[e.node].requires)}, got {sorted(e.bindings)}"
            )
        edges[e.node].append(e)
    states, target_refutations = {}, {}
    denied_at = {}

    def walk(key):
        if key in states:
            return states[key]
        n = nodes[key]
        denied_at[key] = {}
        inputs = {k: walk(k) for k in n.requires}
        children = {k: walk(k) for k in n.children}
        if any(v.status != "SUPPORTED" for v in inputs.values()):
            result = State(
                "UPSTREAM_BLOCKED",
                spans=unique(s for v in inputs.values() for s in v.spans),
                gaps=unique(g for v in inputs.values() for g in v.gaps),
            )
        elif n.kind == "LOOKUP":
            linked = [
                e
                for e in edges[key]
                if all(norm(e.bindings[k]) == norm(v.value) for k, v in inputs.items())
            ]
            supported = {
                norm(e.value): e.value for e in linked if e.verdict == "SUPPORTS"
            }
            denied = {norm(e.value) for e in linked if e.verdict == "REFUTES"}
            for e in linked:
                if e.verdict == "REFUTES":
                    denied_at[key].setdefault(norm(e.value), []).append(e.span)
                    if e.target:
                        target_refutations.setdefault(norm(e.value), []).append(e.span)
            proof = unique(e.span for e in linked if e.verdict != "TRAP_REJECTED")
            if len(supported) > 1 or supported.keys() & denied:
                result = State("CONFLICTED", spans=proof, gaps=(n.claim,))
            elif supported:
                result = State(
                    "SUPPORTED",
                    next(iter(supported.values())),
                    unique(
                        [s for v in inputs.values() for s in v.spans]
                        + [e.span for e in linked if e.verdict == "SUPPORTS"]
                    ),
                )
            else:
                result = State(
                    "CONTRADICTED" if denied else "UNKNOWN",
                    spans=proof,
                    gaps=(n.claim,),
                )
        else:
            all_children = list(children.values())
            good = [v for v in all_children if v.status == "SUPPORTED"]
            spans = unique(s for v in good for s in v.spans)
            gaps = unique(g for v in all_children for g in v.gaps)
            inherited = []
            if n.kind == "OR":
                inherited = n.children
            elif n.kind == "AND" and all(
                v.status == "SUPPORTED"
                for k, v in children.items()
                if k != n.result_from
            ):
                inherited = [n.result_from]
            for child in inherited:
                for value, citations in denied_at[child].items():
                    denied_at[key][value] = unique(
                        (*denied_at[key].get(value, ()), *citations)
                    )
            answers = {norm(v.value) for v in good}
            incompatible = any(children[k].status == "CONFLICTED" for k in inherited)
            if n.kind == "OR" and (len(answers) > 1 or answers & denied_at[key].keys()):
                incompatible = True
            if incompatible:
                evidence = unique(s for v in all_children for s in v.spans)
                result = State("CONFLICTED", spans=evidence, gaps=(n.claim,))
            elif n.kind == "OR" and good:
                result = State("SUPPORTED", good[0].value, spans)
            elif len(good) != len(children):
                result = State(
                    "UNKNOWN",
                    spans=unique(s for v in all_children for s in v.spans),
                    gaps=gaps or (n.claim,),
                )
            else:
                value = (
                    children[n.result_from].value
                    if n.kind == "AND"
                    else derive(n, [v.value for v in good])
                )
                if n.labels and any(
                    norm(label)
                    not in norm(case.question + " " + " ".join(texts[s] for s in spans))
                    for label in n.labels
                ):
                    value = None
                result = (
                    State("SUPPORTED", value, spans)
                    if value
                    else State("UNKNOWN", spans=spans, gaps=(n.claim,))
                )
        states[key] = result
        return result

    root = walk(path.graph.root)
    for value, citations in denied_at[path.graph.root].items():
        target_refutations.setdefault(value, []).extend(citations)
    return root, target_refutations, root.status == "CONFLICTED", states


def close(case, paths, *, blocked_values=()):
    paths = tuple(paths)
    if not paths:
        raise ValueError("empty proof set")
    evaluations = [evaluate(case, p) for p in paths]
    roots = [r for r, _, _, _ in evaluations]
    good = [r for r in roots if r.status == "SUPPORTED"]
    values = {norm(r.value) for r in good}
    veto = {key for _, refs, _, _ in evaluations for key in refs}
    conflict = (
        len(values) > 1 or bool(values & veto) or any(c for _, _, c, _ in evaluations)
    )
    if good and not conflict:
        return Diagnosis(
            decision="ANSWER",
            answer=good[0].value,
            gaps=(),
            citations=tuple(sorted({s for r in good for s in r.spans})),
            explanation="The verified premises close a path to the answer.",
        )
    refs = {s for r in roots for s in r.spans}
    refs.update(
        s
        for _, refuted, _, _ in evaluations
        for v in values
        for s in refuted.get(v, [])
    )
    details = describe_gap(
        case, paths, evaluations, conflict, blocked_values=blocked_values
    )
    refs.update(s for fact in details.known_facts for s in fact.citations)
    return Diagnosis(
        decision="ABSTAIN",
        answer=None,
        gaps=(details.missing_relation,),
        citations=tuple(sorted(refs)),
        explanation=details.evidence_needed,
        gap_detail=details,
    )


def validate_walk_proposal(case, original, checked, allow_edit):
    candidate = checked.path
    if (original.path_id, original.version) != (candidate.path_id, candidate.version):
        raise ValueError("path identity changed")
    changed = original.graph != candidate.graph
    if changed and (not allow_edit or not checked.revisions):
        raise ValueError("unauthorized or ungrounded structural revision")
    original_nodes = {n.id: n for n in original.graph.nodes}
    revised_nodes = {n.id: n for n in candidate.graph.nodes}
    if (
        original.graph.root != candidate.graph.root
        or original_nodes[original.graph.root].claim
        != revised_nodes[candidate.graph.root].claim
    ):
        raise ValueError("revision changed the immutable root target")
    if not changed and checked.revisions:
        raise ValueError("structural revision reported on an unchanged graph")
    def requirement(nodes, key):
        node = nodes.get(key)
        return None if node is None else node.model_dump(exclude={"evidence_needed"})

    for e in candidate.links:
        if e in original.links:
            continue
        if (
            allow_edit
            and changed
            and requirement(original_nodes, e.node) != requirement(revised_nodes, e.node)
        ):
            continue
        rejected_existing = e.verdict == "TRAP_REJECTED" and any(
            (old.node, old.span, old.quote, old.value, old.bindings)
            == (e.node, e.span, e.quote, e.value, e.bindings)
            for old in original.links
        )
        if not rejected_existing:
            raise ValueError(
                "new evidence on an unchanged node is outside Walker permissions"
            )
    sources = {**case.texts(), "QUESTION": case.question}
    for rev in checked.revisions:
        if rev.quote not in sources.get(rev.span, ""):
            raise ValueError("revision lacks an exact question or context quotation")
    evaluate(case, candidate)
    return candidate


def validate_revision_review(candidate, review):
    if review is None:
        raise ValueError("independent review required before using a structural revision")
    if sorted(r.index for r in review.links) != list(range(len(candidate.links))):
        raise ValueError("independent review did not cover every proposed link exactly once")
    if not (
        review.target_preserved
        and review.changed_requirements_justified
        and all(r.justified for r in review.links)
    ):
        raise ValueError("independent review rejected the structural revision")


def validate_walk(case, original, checked, allow_edit, *, review=None):
    candidate = validate_walk_proposal(case, original, checked, allow_edit)
    if candidate.graph != original.graph:
        validate_revision_review(candidate, review)
    return candidate
