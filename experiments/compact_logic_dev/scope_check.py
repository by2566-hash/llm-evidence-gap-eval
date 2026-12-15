"""Opt-in paired Dev intervention. Keep the original CL-Dev-1 evaluator intact."""

import re

from logic import evaluate, normalize, units_match

_TIME = {
    "part": r"dawn|noon|dusk|midnight|morning|afternoon|evening|night",
    "weekday": r"monday|tuesday|wednesday|thursday|friday|saturday|sunday",
}
_EVENT = r"trial|round|race|run|test|phase|batch|heat|session|cycle"
_MULTI = re.compile(
    r"\b(?:between|across|versus|vs|combined|both|each|every|respectively|"
    r"before the|after the|compared|relative to|same as|except|excluding|instead of|rather than|not on|\w+ through)\b"
    r"|\b(?:trials|rounds|races|runs|tests|phases|batches|heats|sessions|cycles)\b",
    re.I,
)
_RELATIVE = r"following|next|previous|prior|preceding|same|current|this"


def anchors(text):
    """Extract explicit scope markers only. Do not infer an event from a bare number."""
    result = {}
    for kind, terms in _TIME.items():
        for match in re.findall(rf"\b(?:{terms})\b", text, re.I):
            result.setdefault(kind, set()).add(match.lower())
    for event, tag in re.findall(rf"\b({_EVENT})\s+([a-z]|\d+)\b", text, re.I):
        if tag != "a":
            result.setdefault(event.lower(), set()).add(tag.lower())
    for tag, event in re.findall(rf"\b({_RELATIVE})\s+({_EVENT})\b", text, re.I):
        role = tag.lower()
        if role in ("same", "current", "this"):
            role = "current"
        elif role in ("following", "next"):
            role = "next"
        else:
            role = "previous"
        result.setdefault(event.lower(), set()).add(role)
    return result


def mismatch(question, target, source):
    """A veto requires agreement of question and target, and explicit source divergence."""
    if any(_MULTI.search(t) for t in (question, target, source)):
        return None
    q, t, s = map(anchors, (question, target, source))
    if any(len(values) > 1 for mapping in (q, t, s) for values in mapping.values()):
        return None
    for kind in sorted(s):
        observed = next(iter(s[kind]))
        # A generic definite event may contrast with an explicitly shifted event.
        if observed in ("next", "previous") and kind not in q and kind not in t:
            if all(
                re.search(rf"\bthe {re.escape(kind)}\b", v, re.I)
                for v in (question, target)
            ):
                return {"field": kind, "requested": "current", "source": observed}
        if kind not in q or q[kind] != t.get(kind) or observed in q[kind]:
            continue
        requested = next(iter(q[kind]))
        if kind == "part" and {observed, requested} not in (
            {"dawn", "evening"},
            {"morning", "evening"},
            {"morning", "afternoon"},
            {"dawn", "afternoon"},
            {"dawn", "dusk"},
            {"noon", "midnight"},
        ):
            continue
        if kind not in _TIME:

            def tag_type(tag):
                return (
                    "relative"
                    if tag in ("current", "next", "previous")
                    else ("number" if tag.isdigit() else "letter")
                )

            if tag_type(observed) != tag_type(requested):
                continue
            if observed.isdigit() and int(observed) == int(requested):
                continue
        return {"field": kind, "requested": requested, "source": observed}
    return None


def checked(plan, case):
    """Replay only valid plans. Preserve ordinary validation and genuine competing evidence."""
    baseline, trace = evaluate(plan, case)
    removed = []
    needs = []
    texts = case.texts()
    for need in plan.needs:
        kept = []
        target = need.target
        for obs in need.observations:
            matches = all(
                normalize(getattr(obs.fact, k)) == normalize(getattr(target, k))
                for k in ("entity", "relation", "scope")
            )
            reason = None
            if matches and units_match(
                normalize(target.unit), normalize(obs.fact.unit)
            ):
                reason = mismatch(case.question, target.scope, texts[obs.span])
            if reason:
                removed.append(dict(need=need.name, span=obs.span, **reason))
            else:
                kept.append(obs)
        needs.append(need.model_copy(update={"observations": kept}))
    if removed:
        baseline, trace = evaluate(plan.model_copy(update={"needs": needs}), case)
    return baseline, dict(trace, source_scope_rejections=removed)
