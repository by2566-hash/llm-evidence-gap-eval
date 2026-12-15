"""One-call reader and bounded local proof evaluator for the Compact Dev candidate."""

from dataclasses import dataclass, replace
from fractions import Fraction
import re
from typing import Literal

from pydantic import Field, model_validator
from src.contracts import Diagnosis, GapDetail, KnownFact, Strict, Text, SpanID, digest
from src.pipeline import typed


class Slot(Strict):
    entity: Text
    relation: Text
    scope: Text
    unit: Text


class Observation(Strict):
    fact: Slot
    value: Text
    span: SpanID
    quote: Text


class Need(Strict):
    name: Text
    target: Slot
    observations: list[Observation]


class Step(Strict):
    name: Text
    op: Literal["and", "or", "lt", "gt", "divide", "not", "alternate"]
    rule_spans: tuple[SpanID, ...] = ()
    inputs: list[Text] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def arity(self):
        expected = 1 if self.op == "not" else 2
        if (
            self.op in ("and", "or", "alternate")
            and len(self.inputs) < 2
            or self.op not in ("and", "or", "alternate")
            and len(self.inputs) != expected
        ):
            raise ValueError("Invalid operator arity")
        return self


class Plan(Strict):
    needs: list[Need] = Field(min_length=1, max_length=16)
    steps: list[Step] = Field(max_length=16)
    root: Text
    true_answer: Text
    false_answer: Text
    draft_answer: Text | None


PROMPT = """Read the question and all facts once. Return a compact program, not a diagnosis.
First specify the necessary raw values as needs. Each target gives entity, relation, scope (time,
event or condition) and unit. Extract observations from their own exact quotes. Describe what the
source actually says, including different events and objects. Use identical canonical terms only
when equivalent. Include near misses as separate observations with their ACTUAL scope and relation.
Use [] for absence. Do not guess. Use plain numeric strings copied from quotes for numbers and
thresholds, and literal quoted names for identity lookups. For direct Boolean facts use true/false
with unit bool, recording polarity of the requested proposition. A failed prerequisite means false,
not missing. Units are canonical singular nouns, kPa or MPa, or text. Scope can be 'general'.
Use earlier names only. gt and lt compare two measured values; divide computes a rate.
Use and/or/not on Boolean results for explicit rules. Use alternate for independently sufficient
proofs of the same proposition or value. Include direct comparisons when available. Avoid
unused nodes. Never create a need for a computed result. Include rule evidence for logical operations
via rule_spans when given. Use [] for computations implicit in the question. Pick root. For yes/no use Yes and No labels;
for comparisons true_answer and false_answer must name the winner for each outcome of the root.
For a name lookup use unit text and empty placeholder labels 'NA'. Give a short draft_answer or null."""


@dataclass(frozen=True)
class State:
    value: object
    unit: str
    refs: tuple = ()
    gaps: tuple = ()
    conflict: bool = False


def unique(items):
    return tuple(dict.fromkeys(items))


def normalize(s):
    return " ".join(s.split()).casefold()


def parse_value(obs):
    value = obs.value.strip()
    unit = normalize(obs.fact.unit)
    if unit == "bool":
        if value.lower() not in ("true", "false"):
            raise ValueError("Boolean polarity required")
        return value.lower() == "true", unit
    if unit == "text":
        if normalize(value) not in normalize(obs.quote):
            raise ValueError("Unquoted name")
        return value, unit
    if not re.fullmatch(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", value):
        raise ValueError("Non-decimal measurement")
    numbers = re.findall(
        r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?!\w|\.\d)", obs.quote
    )
    if value not in numbers:
        raise ValueError("Number absent from quote")
    amount = Fraction(value.replace(",", ""))
    if unit == "mpa":
        return amount * 1000, "kpa"
    return amount, unit


def units_match(a, b):
    return a == b or {a, b} <= {"mpa", "kpa"}


def leaf(need, texts, rejected, *, ignore_scope=False):
    t = need.target
    name = f"{t.entity} / {t.relation} / {t.scope} / {t.unit}"
    values = {}
    for obs in need.observations:
        if obs.quote not in texts.get(obs.span, ""):
            raise ValueError("Unbound quotation")
        diffs = [
            f
            for f in ("entity", "relation", "scope")
            if not (ignore_scope and f == "scope")
            and normalize(getattr(t, f)) != normalize(getattr(obs.fact, f))
        ]
        if not units_match(normalize(t.unit), normalize(obs.fact.unit)):
            diffs.append("unit")
        if diffs:
            rejected.append(dict(need=need.name, span=obs.span, mismatches=diffs))
            continue
        value, unit = parse_value(obs)
        values.setdefault((value, unit), obs.span)
    if len(values) > 1:
        return State(
            None,
            normalize(t.unit),
            tuple(values.values()),
            ("Resolve conflicting values for " + name,),
            True,
        )
    if not values:
        unit = normalize(t.unit)
        return State(None, "kpa" if unit == "mpa" else unit, gaps=(name,))
    (value, unit), span = next(iter(values.items()))
    return State(value, unit, (span,))


def combine(op, args):
    refs = unique(ref for s in args for ref in s.refs)
    gaps = unique(g for s in args for g in s.gaps)
    unit = args[0].unit
    if op in ("and", "or", "not"):
        if any(s.unit != "bool" for s in args):
            raise ValueError("Logical operator needs propositions")
        if op != "not":
            decisive = op == "or"
            for s in args:
                if s.value is decisive:
                    return s
        if gaps:
            return State(None, "bool", refs, gaps, any(s.conflict for s in args))
        return State(not args[0].value if op == "not" else op == "and", "bool", refs)
    if op == "alternate":
        if any(s.unit != unit for s in args):
            raise ValueError("Alternative paths must share type")
        good = [s for s in args if s.value is not None]
        if len({s.value for s in good}) > 1 or any(s.conflict for s in args):
            return State(
                None,
                unit,
                refs,
                ("Resolve incompatible evidence for the requested answer",),
                True,
            )
        if good:
            return min(good, key=lambda s: len(s.refs))
        return min(args, key=lambda s: len(s.gaps))
    a, b = args
    if any(s.unit in ("text", "bool") for s in args):
        raise ValueError("Numeric operands required")
    if op != "divide" and a.unit != b.unit:
        raise ValueError("Invalid unit comparison")
    target_unit = a.unit + "/" + b.unit if op == "divide" else "bool"
    if gaps:
        return State(None, target_unit, refs, gaps, any(s.conflict for s in args))
    if op == "divide":
        if b.value == 0:
            raise ValueError("Undefined ratio")
        return State(a.value / b.value, target_unit, refs)
    return State(a.value > b.value if op == "gt" else a.value < b.value, "bool", refs)


ABLATIONS = ("ignore_scope", "require_all", "first_path")


def evaluate(plan, case, *, ablate=None):
    if ablate is not None and ablate not in ABLATIONS:
        raise ValueError("Unknown intervention")
    texts = case.texts()
    states, rejected, used = {}, [], set()
    proofs = {}
    for need in plan.needs:
        if need.name in states:
            raise ValueError("Duplicate need")
        states[need.name] = leaf(
            need, texts, rejected, ignore_scope=ablate == "ignore_scope"
        )
        item = states[need.name]
        proofs[need.name] = (
            (f"{need.name} = {item.value} [{', '.join(item.refs)}]",)
            if item.value is not None
            else ()
        )
    for step in plan.steps:
        if set(step.rule_spans) - texts.keys():
            raise ValueError("Unbound rule")
        if step.name in states or any(k not in states for k in step.inputs):
            raise ValueError("Duplicate step or unresolved dependency")
        args = [states[k] for k in step.inputs]
        result = combine(step.op, args)
        if ablate == "first_path" and step.op == "alternate":
            result = args[0]
        if (
            ablate == "require_all"
            and step.op in ("and", "or")
            and any(s.gaps for s in args)
        ):
            result = State(
                None,
                "bool",
                unique(r for s in args for r in s.refs),
                unique(g for s in args for g in s.gaps),
                any(s.conflict for s in args),
            )
        if (
            step.name == plan.root
            and step.op in ("lt", "gt")
            and result.value is False
            and states[step.inputs[0]].value == states[step.inputs[1]].value
            and normalize(plan.false_answer) not in ("no", "false")
        ):
            raise ValueError("Tie cannot determine a named winner")
        states[step.name] = replace(result, refs=unique(result.refs + step.rule_spans))
        children = [k for k in step.inputs if states[k] is result] or step.inputs
        premises = unique(line for k in children for line in proofs[k])
        proofs[step.name] = premises + (
            f"{step.name} = {step.op}({', '.join(children)}) = {result.value}",
        )
        used.update(step.inputs)
    if set(states) - used != {plan.root}:
        raise ValueError("Program must have one reachable root")
    root = states[plan.root]
    trace = dict(
        rejected=rejected,
        conflict=root.conflict,
        gaps=root.gaps,
        computed={
            k: str(s.value) if s.value is not None else None for k, s in states.items()
        },
    )
    if root.value is None:
        missing = " AND ".join(root.gaps)
        known = tuple(
            KnownFact(statement=texts[k], citations=(k,))
            for k in root.refs
            if not root.conflict
        )
        detail = GapDetail(
            known_facts=known, missing_relation=missing, evidence_needed=missing
        )
        d = Diagnosis(
            decision="ABSTAIN",
            answer=None,
            citations=root.refs,
            gaps=root.gaps,
            explanation="Unresolved requirement is " + missing,
            gap_detail=detail,
        )
    else:
        if root.unit == "bool":
            if normalize(plan.true_answer) == normalize(plan.false_answer):
                raise ValueError("Ambiguous Boolean labels")
            answer = plan.true_answer if root.value else plan.false_answer
        else:
            answer = str(root.value)
        d = Diagnosis(
            decision="ANSWER",
            answer=answer,
            citations=root.refs,
            gaps=(),
            explanation=". ".join((*proofs[plan.root], f"Answer = {answer}")),
        )
    trace["draft_changed"] = plan.draft_answer != d.answer
    trace["ops"] = [step.op for step in plan.steps]
    return d.check(case), trace


async def diagnose(model, case):
    plan = await typed(model, "compact_logic", PROMPT, case.visible(), Plan)
    diagnosis, trace = evaluate(plan, case)
    trace["ablation"] = {}
    for mode in ABLATIONS:
        try:
            changed, _ = evaluate(plan, case, ablate=mode)
            trace["ablation"][mode] = dict(
                decision=changed.decision,
                answer=changed.answer,
                citations=changed.citations,
            )
        except ValueError as exc:
            trace["ablation"][mode] = dict(decision="ERROR", error=str(exc))
    key = digest(["compact_logic", digest(case), model.config.model, digest(plan)])
    model.ledger.seal(key, case, "compact_logic", diagnosis)
    return key, diagnosis, trace
