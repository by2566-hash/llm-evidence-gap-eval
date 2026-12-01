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


def derive(node, values):
    if node.op == "equal":
        return str(norm(values[0]) == norm(values[1])).lower()
    try:
        if node.op == "earlier" and all(
            re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) for v in values
        ):
            dates = [date.fromisoformat(v) for v in values]
            return (
                node.labels[dates.index(min(dates))] if dates[0] != dates[1] else None
            )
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


def close(case, paths):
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
    details = describe_gap(case, paths, evaluations, conflict)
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
