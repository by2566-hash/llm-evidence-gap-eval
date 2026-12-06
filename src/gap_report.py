"""Render open proof dependencies without distributing AND across alternative paths."""

import re

from .contracts import GapDetail, KnownFact


def _redact_pattern(value):
    prefix = r"(?<!\w)" if value[0].isalnum() or value[0] == "_" else ""
    suffix = r"(?!\w)" if value[-1].isalnum() or value[-1] == "_" else ""
    return re.compile(prefix + re.escape(value) + suffix, re.IGNORECASE)


def _strip_examples(text):
    cleaned = re.sub(
        r"\s*\((?:e\.g\.,?|for example\b|such as\b|like\b)[^)]*\)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s*（(?:例如|比如)[^）]*）", "", cleaned)


def _sanitize_text(text, patterns, fallback):
    if not text:
        return text
    cleaned = _strip_examples(text)
    for pattern in patterns:
        cleaned = pattern.sub("[unresolved]", cleaned)
    cleaned = re.sub(r"\s+([.,;:?!])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if not cleaned or cleaned in {"[unresolved]", "[unresolved]."}:
        return fallback
    return cleaned


class RepairFormula:
    def __init__(self):
        self.terms = []
        self.index = {}

    def term(self, relation, evidence, children=()):
        entry = (relation, evidence, children)
        if entry not in self.index:
            self.index[entry] = len(self.terms)
            self.terms.append(entry)
        return self.index[entry]

    def group(self, operator, children):
        ordered = tuple(dict.fromkeys(i for i in children if i is not None))
        if not ordered:
            raise ValueError("an open repair group needs at least one requirement")
        # Absorb A AND B when A is another sufficient route (and the dual for AND).
        other = "AND" if operator == "OR" else "OR"
        sets = [
            frozenset(self.terms[i][2])
            if self.terms[i][0] == other and self.terms[i][2]
            else frozenset((i,))
            for i in ordered
        ]
        keep = tuple(i for i, s in zip(ordered, sets) if not any(t < s for t in sets))
        if len(keep) == 1:
            return keep[0]
        return self.term(operator, operator, keep)

    def describe(self, root):
        # References to a shared subgraph stay references, even for nested diamonds.
        reachable, pending = set(), [root]
        while pending:
            i = pending.pop()
            if i not in reachable:
                reachable.add(i)
                pending.extend(self.terms[i][2])
        groups = [i for i in sorted(reachable) if self.terms[i][2]]
        if not groups:
            return self.terms[root][:2]

        numbers = {term: str(n) for n, term in enumerate(groups, 1)}

        def render(column):
            lines = []
            for i in groups:
                operator, _, children = self.terms[i]
                parts = [
                    "group " + numbers[j] if j in numbers else self.terms[j][column]
                    for j in children
                ]
                description = "(" + f" {operator} ".join(parts) + ")"
                if len(groups) == 1:
                    return description
                lines.append(f"group {numbers[i]} = {description}")
            return f"Required: group {numbers[root]}. " + ". ".join(lines)

        return render(0), render(1)


def competing_values(path, states):
    """Track values at the answer scope, omitting values of unrelated operands."""
    nodes = {n.id: n for n in path.graph.nodes}
    pending, seen, values = [path.graph.root], set(), set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        node, state = nodes[key], states[key]
        if state.status == "SUPPORTED":
            values.add(state.value)
        elif state.status == "CONFLICTED":
            if node.kind == "OR":
                pending.extend(node.children)
            elif node.kind == "AND":
                pending.append(node.result_from)
            elif node.kind == "LOOKUP":
                for edge in path.links:
                    if (
                        edge.node == key
                        and edge.verdict != "TRAP_REJECTED"
                        and all(
                            states[k].value.casefold() == v.casefold()
                            for k, v in edge.bindings.items()
                        )
                    ):
                        values.add(edge.value)
    return values


def describe_gap(case, paths, evaluations, conflict, *, blocked_values=()):
    formula = RepairFormula()
    routes = []
    facts = {}
    contested, blocked = set(), set()
    target_values = set()
    if conflict:
        for path, (_, _, _, states) in zip(paths, evaluations, strict=True):
            target_values.update(competing_values(path, states))
    normalized_targets = {v.casefold() for v in target_values}
    supported_values = {
        state.value.casefold()
        for _, _, _, states in evaluations
        for state in states.values()
        if state.status == "SUPPORTED" and state.value
    }
    allowed_values = set(supported_values)
    if conflict:
        allowed_values.update(normalized_targets)
    raw_blocked = {str(v).strip() for v in blocked_values if str(v).strip()}
    for path, (_, _, _, states) in zip(paths, evaluations, strict=True):
        for edge in path.links:
            state = states.get(edge.node)
            if edge.verdict in {"TRAP_REJECTED", "REFUTES"}:
                raw_blocked.add(edge.value.strip())
            elif edge.verdict == "SUPPORTS" and (
                state is None or state.status != "SUPPORTED"
            ):
                raw_blocked.add(edge.value.strip())
    patterns = [
        _redact_pattern(val)
        for val in sorted(raw_blocked, key=len, reverse=True)
        if len(val) >= 2 and val.casefold() not in allowed_values
    ]
    for path, (root, _, _, states) in zip(paths, evaluations, strict=True):
        nodes = {n.id: n for n in path.graph.nodes}
        repairs = {}
        # evaluate() inserts each node after its prerequisites and children.
        for key, state in states.items():
            node = nodes[key]
            bindings = [
                f"{_strip_examples(nodes[k].claim).strip()} = {states[k].value}"
                for k in node.requires
                if states[k].status == "SUPPORTED"
            ]
            scope = " (" + ", ".join(bindings) + ")" if bindings else ""
            if state.status == "SUPPORTED":
                relation = _strip_examples(node.claim).strip() + scope
                repairs[key] = None
                if node.kind == "LOOKUP":
                    if state.value.casefold() in normalized_targets:
                        continue
                    alternatives = facts.setdefault(relation, {})
                    alternatives.setdefault(state.value, set()).update(state.spans)
                continue
            safe_claim = _sanitize_text(
                node.claim, patterns, f"Unresolved requirement ({node.id})"
            )
            relation = safe_claim + scope
            if state.status == "CONFLICTED":
                contested.add(relation)
                repairs[key] = formula.term(
                    f"Conflicting evidence for {relation}",
                    f"Evidence resolving the incompatible values for {relation}",
                )
            elif state.status == "UPSTREAM_BLOCKED":
                repairs[key] = formula.group("AND", [repairs[k] for k in node.requires])
                blocked.add(relation)
            elif node.kind != "LOOKUP" and any(
                repairs[k] is not None for k in node.children
            ):
                op = "OR" if node.kind == "OR" else "AND"
                repairs[key] = formula.group(op, [repairs[k] for k in node.children])
            else:
                default_evidence = (
                    f"A passage establishing {safe_claim}"
                    if node.kind == "LOOKUP"
                    else f"Evidence resolving {safe_claim} from the verified inputs"
                )
                evidence = (
                    _sanitize_text(node.evidence_needed, patterns, default_evidence)
                    if node.evidence_needed
                    else default_evidence
                )
                if state.status == "CONTRADICTED":
                    evidence = f"Resolve the counterevidence and establish {safe_claim}"
                repairs[key] = formula.term(relation, evidence + scope)
        if root.status != "SUPPORTED":
            routes.append(repairs[path.graph.root])
    known = tuple(
        KnownFact(statement=f"{claim} = {value}", citations=tuple(sorted(refs)))
        for claim, alternatives in facts.items()
        if len(alternatives) == 1 and claim not in contested
        for value, refs in alternatives.items()
    )
    if conflict:
        relation = f"Incompatible evidence about the answer to: {case.question}"
        values = ", ".join(sorted(target_values))
        needed = f"Resolve the cited counterevidence and establish the applicable answer to: {case.question}"
        if values:
            needed += f" Contested value(s): {values}."
    else:
        relation, needed = formula.describe(formula.group("OR", routes))
        if blocked:
            needed += (
                ". Once its prerequisites are bound, recheck each applicable dependent lookup: "
                + ", ".join(sorted(blocked))
            )
    return GapDetail(
        known_facts=known, missing_relation=relation, evidence_needed=needed
    )
