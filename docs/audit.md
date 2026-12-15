# Auditing the evidence

## Follow one family

From the repository root run `python3 -B scripts/trace_family.py`. Use `--family 8` for the individual record. The script checks the replay manifest before joining the original incomplete diagnosis, the Reader snapshot and the repair ratings. Row numbers are local pseudonyms. An ERROR may occur even when a generation was attempted.

For Structured, families 2, 8 and 11 had correct answers with inadequate citations after successful identification and selection. Families 5, 9 and 12 still abstained. Families 3, 6, 7 and 10 recovered. Family 4 recovered without strict diagnosis. This is an exploratory partition, conditioned on the observed system. It is not an estimate of how a new answerer would perform.

## What is being counted?

- **Diagnosis.** Use the [recorded decision and field ratings](../replay/data/diagnosis.csv). Full coverage alone does not meet the strict endpoint. The exploratory joint diagnosis score combines strict gaps on insufficient inputs and supported correct answers on sufficient inputs.
- **Repair.** For each original family, recovery equals effective selection × correct answer × adequate submitted citations. Strict diagnosis is not a factor. Static repair shuffles evidence. Runtime repair appends the selected passage. These inputs are not interchangeable.
- **Execution.** The [task ledger](../replay/data/tasks.csv) contains 368 valid results, 16 errors and six blocked dependencies. A blocked task is not an abstention. There were 450 uncached calls for the main study and 25 for probes. Each task can involve multiple calls. In repair.csv, answerer and reuse are indicators, not request identifiers. Among effective main selections, 52 answerer calls included 40 cache hits. All 57 executed Oracle tasks reused answers.
- **Statistics.** Resample the 12 families as units. The planned contrast and four secondary intervals use the archived bootstrap settings. Exact discordant-pair checks are unadjusted and retrospective. Removing one newly recovered family changes the recovery difference to 2/11. The 20-point target was proposed after results were known.

## Who evaluated what?

1. Two people reviewed the benchmark before inference. For the 12 gaps they gave 23 abstentions and one ambiguous response. Both selected every effective option and also checked 36 variants each. The project lead locked the references. This was item review.
2. After aggregate execution results became available, GPT-6-Luna A replaced the originally planned GPT-4o judge. Medium reasoning and a 4,000-token output cap were used. Against an AI-assisted development panel, full applicable-field agreement was 28/30 and 29/30 across two runs. Coverage κ was 0.744186 in both, below 0.75. The original DEV_NO_GO and CAL-07 disagreement remain. The lead granted a post hoc exception. No label was removed to raise agreement.
3. Of 307 logical scoring keys, 31 were deterministic decision errors. The remaining 276 mapped to 203 distinct semantic requests. [Routing](../replay/luna_routing.py) and [instructions](../replay/answer_instruction.txt) supplement the [historical judge code](../src/judge.py). A spot check found one answer-field disagreement in which the explanation received credit. The citation failure still precluded recovery.
4. Development review used two AI readings and initial lead adjudication, followed by separate GPT-6 Codex contexts and AI arbitration. The exact build was unavailable. The contexts shared a workspace. Repeated exposure and correlated model errors limit independence. E12 item review was retrospective. [Development scoring](../experiments/structured_v3_auto02/score.py) is provided for inspection, with private review inputs excluded.

## Interpreting the validator

The model interprets subject, direction, time, necessity, counterevidence and alternative proofs. Python checks types, action consistency, IDs and request binding, computes on declared premises, and enforces the stated delivery policy. A valid identifier need not support a claim. UNKNOWN and CONTRADICTED are detectable statuses. The flat checklist cannot by itself tell whether either blocks the submitted conclusion.

The original gate did not fire on the 48 frozen Structured diagnoses. In the E12 stress panel, the final adjudication classified the original 43 blocked grounded drafts as 25 omitted premises, 17 expression cases and one status error. The 17 positions span 15 distinct objects and five families. The earlier conservative screen found 14. Neither proves that the proposed new prompt would help.

The warning-only replay retained the rest of the contract. Its older proxy counted 26/96 original deliveries and 68/96 under warning-only. Execution errors dropped from 60 to 7 of 192, but answers on insufficient evidence rose from 0 to 8 of 96. These proxy counts must stay separate from the later 27/96 original semantic deliveries. See the [synthetic boundary tests](../tests/test_public_examples.py).

## Reuse and future work

Pin the current commit when citing the results. Keep replay inputs immutable and maintain a separate branch for new studies. Record new source versions, family overlap checks, scoring rules, budget and planned contrasts before collecting new results. Use new families for confirmation and distinguish responses, retries and cache hits. No archived question or judgment in this repository should count as fresh confirmation data.

[Trace export](../experiments/trace_audit_20261212/trace_export.py), [scoring orchestration](../scripts/score_luna_a.py) and [archive audit](../scripts/audit_luna_results.py) document the owner workflow. They depend on private inputs and local modules. The public checks cover arithmetic and portable implementation behavior. They cannot establish the truth of every label or reconstruct an unshared generation.
