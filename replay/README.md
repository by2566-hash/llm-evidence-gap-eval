# Do LLMs Know What Evidence They Need? From Evidence Gap Diagnosis to Supported Answers

Offline evidence tables. Run these commands inside the replay directory with Python 3.11 or newer and assertions enabled.

```sh
python3 -B reproduce.py > replay.json
```

This command needs only the standard library. It verifies each listed SHA-256, recomputes results from the six position tables, compares the result with `expected.json` and emits JSON. A mismatch stops execution. It uses no credentials, model calls, private paths or downloads.

## Scope

The replay reconstructs the five-method comparison, five paired contrasts with intervals and leave-one-family-out ranges, stage changes, family overlap, report effects, shared responses, task statuses, total generation estimates and the two development comparisons. It uses existing scores. It cannot independently establish the correctness of a semantic label or reproduce a model generation. We exclude source passages, responses, private reviews, credentials and cache databases. Rights to redistribute the source material have not been established.

- The shared implementation is in [../src](../src/). The [grading notes](../docs/research.md) explain the judge exception. The actual answer instruction is in [answer_instruction.txt](answer_instruction.txt) and [luna_routing.py](luna_routing.py) records the action router. The historical default in src/judge.py is superseded.
- Only the Test position tables use the same 1–12 family numbers, sorted by the original source identifier to reproduce the seeded bootstrap. Development numbering is local to each panel. No split shares a meaning for its numeric IDs.

## Reading the tables

|File|Rows|Unit and interpretation|
|---|---:|---|
|diagnosis.csv|240|Five methods × twelve families × four conditions. Strict identification requires abstention, full coverage and no unnecessary request. Unsupported counts an answer on an insufficient input or an answer without support.|
|repair.csv|132|60 report-conditioned, 12 omitted-field and 60 Oracle tasks. A blocked Oracle row can have the option assigned. Execution status takes precedence. Recovery requires effective selection, correct submitted answer and sufficient formal citations.|
|reader.csv|47|Observed reader snapshots. The verifier output equals the committed diagnosis on these traces. A missing trace is excluded from stage counts only.|
|tasks.csv|390|All scheduled terminal task statuses including probes. These overlap the earlier tables. Logical calls include cache hits. New requests exclude them. Costs are estimated in billionths of a dollar at the recorded rates.|
|e11.csv|576|Applicability. Two models, two prompts, three rounds, twelve families and four variants. Compare misbinding on distractors and check supported delivery on sufficient inputs.|
|e12.csv|384|Sufficiency. Same design with eight families. Both development tables use the final AI-assisted adjudications. No warning-only proxy scores are mixed in.|

For Test, inapplicable fields contribute zero to aggregate numerators. Condition and action define eligibility. For development, C counts correct drafts, G adds citation support, K is the part of G blocked by the open-item policy, O denotes other delivery loss, D equals G minus K and O. M flags a detected missing premise where assessed. Strict delivery adds checklist completeness and fidelity. Empty cells are inapplicable. A and B mean original and study-specific intervention. A repetition is not a new family.

Paired differences use the second condition minus the first. An increase in unsupported answers is adverse. The replay resamples whole family sums in frozen order with 1,000 draws and seed 1011. This fixed-denominator shortcut applies to the five balanced contrasts only. Indices 24 and 974 are zero-based. Intervals condition on the observed generations and ratings.
## Post hoc checks in the reviewed edition

After running the main replay, run the following in the extracted directory.

```sh
python3 -B paired_checks.py > checks.json
cmp checks.json paired_expected.json
```

The script pairs each family once, verifies the fixed-answer identity for Combined under each selector setting and reports the two-sided exact conditional McNemar sensitivities from Appendix E. A hit means that the selector supplied the adjudicated option. Each hit shares the observed Oracle response and frozen ratings in that family. This grouping uses the observed answer after passage selection. It cannot serve as an input to selection or predict a new generation. The three unadjusted tests are retrospective. The original bootstrap, ratings and results are unchanged.

## Exploratory and pilot checks for the revised paper

Run python3 -B supplement_checks.py after the two checks above. This recomputes Table 7's exploratory score Q from the 240 individual diagnoses. The denominator includes all 48 inputs per method. The files under supplement/ give aggregate pilot results for Compact, Compact Logic and the original-prompt warning-only replay. The script checks the arithmetic of these aggregates. It does not rerun a validator on model responses or regrade pilot outputs. The warning-only replay uses historical proxy grades, unlike the adjudicated development labels in data/e12.csv. Pilot inspections, counterexamples, per-field judge calibration and reviewer deliberations cannot be reconstructed from this course package.
