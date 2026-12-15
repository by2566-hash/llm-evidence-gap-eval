# Experiment index and decision history

[Results](../README.md) · [Audit guide](audit.md) · [Offline commands](reproduction.md)

The study asks where a repair breaks down. A successful diagnosis, a useful passage and a supported answer are three distinct observations. The first three sections of the project address those outcomes. The development work probes potential improvements after seeing Test behavior.

**Evidence key.** Row replay recomputes from anonymous judgments. Aggregate checks verify arithmetic on reported counts. Archive analysis needs private logs or annotations. Synthetic tests exercise code with constructed inputs. A proposal has no measured effect.

## The frozen comparison

| Method | Controlled question | Mechanism |
|---|---|---|
| Direct | How far does the answer-or-abstain instruction get? | Answer, cite, or report the missing evidence. |
| Structured | Does making requirements explicit help? | One call produces a checklist and diagnosis. V0 enforces the delivery contract. |
| Identify–Verify | Can a second check correct the draft? | Inspect an initial decision against the supplied evidence. |
| Certify Fixed | What happens if a planned set of requirements stays fixed? | Link the proposed evidence graph to the text and apply deterministic closure. |
| Combined | What changes with a reader, explicit link verification and a conditional reread? | Use the planned graph, allow evidence updates, then close and seal. |

See the [pipeline](../src/pipeline.py), [verification analysis](../src/verification.py) and [frozen amendment](../Pre_Test_Protocol_Amendment_20261206.md). The planned primary comparison was Combined versus Certify Fixed. The later choice of Structured for development was retrospective. Computation differs across methods.

| Study | What the data show | Evidence |
|---|---|---|
| C1 · Controlled gaps | The same families test sufficient and incomplete contexts, plus effective and ineffective static repairs. A model can abstain without diagnosing the missing fact. | [240 rows](../replay/data/diagnosis.csv), [construction example](../benchmark/demo.py) |
| C2 · Verification | Walker corrected nine complete trajectories without an observed regression. Two of the nine were original gaps. The 22 rereads used 47,244 logical tokens and changed no final fields. | [47 stage rows](../replay/data/reader.csv), [archive audits](../experiments/test_audit_20261212/) |
| C3 · Report visibility | Selection gained six and lost one family. Recovery gained three and lost none. All three gains followed unchanged reports. The experiment varies report availability, not the source of that report. | [132 rows](../replay/data/repair.csv), [paired checks](../replay/paired_checks.py) |

## Why we stopped adding verification stages

| Study | Observation and decision | Evidence |
|---|---|---|
| [Structured Verify](../experiments/structured_verify_dev/) | A neutral reread and a targeted critic each missed all eight opportunities to retract an insufficient answer. Those opportunities came from just two families. 575/576 planned outcomes observed. | Archive analysis |
| [Two-layer Walker](../experiments/walker_two_layer_dev/) | On 12 link checks the original kept every link. Separating quotation from meaning yielded six correct decisions and six errors. Higher reasoning effort yielded 11 correct and one truncated. Completion confounds the comparison. | Archive analysis |
| [Compact](../experiments/compact_combined_dev/) | A shorter chain cut mean Pro tokens from 4,779 to 1,814 on 32 inputs. Structured used 1,283. No demonstrated recovery advantage over Structured. | [Pilot aggregates](../replay/supplement/compact.csv) |
| [Compact Logic](../experiments/compact_logic_dev/) | Program checks worked on constructed premises. Model-generated inputs yielded 57/108 execution errors versus 23/108 for Structured and 11/72 versus 0/72 answers on insufficient text. | [Pilot aggregates](../replay/supplement/logic.csv) and synthetic tests |
| [Retrieval simulation](../experiments/trace_audit_20261212/retrieval.py) | Top-five lexical overlap missed a citation in 28/48 Verify and 32/47 Walker cases. Keeping cited paragraphs still lost other support. We retained full context. | Offline archive analysis, no retrieval model run |

## What changed when we returned to Structured

All development comparisons below are exploratory. Repetitions share families. There was no independent confirmation study.

| Study | Finding and decision | Evidence |
|---|---|---|
| [Output order, E10](../experiments/structured_repair_dev/) | On six reused families, supported deliveries rose from 4/36 to 15/36. Gains clustered in two families. Keep the original order. | Nonblind archive analysis, [order audit](../experiments/E10_ORDER_AUDIT_20261212.json) |
| [Applicability, E11](../experiments/structured_repair_dev/E11_DESIGN.md) | Distractor errors fell from 4 to 2 of 36 on Pro and stayed at 1 of 36 on Flash. Supported deliveries fell from 143 to 138 of 144. Erroneous abstentions rose from 1 to 6 and execution errors from 8 to 12 per 288 positions. **No promotion.** | [576 rows](../replay/data/e11.csv), AI-assisted decisions |
| [Logical sufficiency, E12](../experiments/structured_repair_dev/E12_DESIGN.md) | Of 96 sufficient positions per arm, both had 70 grounded drafts. V0 blocked 43 vs 45. The intervention gained seven deliveries and lost nine. **No promotion.** | [384 rows](../replay/data/e12.csv), AI-assisted decisions |
| [Gap transfer, E13](../experiments/structured_repair_e13b/audit_e13.py) | Given a marked passage and a verification instruction, adding the gap changed the joint proxy from 6 to 3 of 18 on Pro and 9 to 9 on Flash. Retain the shared answerer. | Archive proxy. The follow-up audit did not generate a new E13b arm. |
| [Answerer comparison, E13c-0](../experiments/e13c_review_20261212/) | On matched effective inputs across orders, 62/72 shared answers and 56/72 Structured drafts received credit. Only 19 of those drafts passed delivery. | Nonblind historical replay. No new E13c run. |
| [V1–V5](../experiments/convergence_audit_20261212/) and [warning-only VS](../experiments/structured_convergence_2/scope.py) | Relaxations admitted unsafe answers. VS released 42 additional proxy successes but also eight answers with missing evidence and three wrong answers on sufficient inputs. Retain V0. | Fixed responses. [Proxy totals](../replay/supplement/validator_proxy.csv) |
| [Representation, E12-R](../experiments/structured_convergence_2/representation.py) | An open item can be irrelevant to a valid negative proof. The proposed panel failed independence because routes and Print shared a two-of-three structure after reversing one condition. **Held, never run.** | Design and panel review only |
| Final confirmation, E14 | No intervention qualified. Original Structured + V0 remains the baseline. No claim of a new method generalizing to unseen families. | Not run |

Earlier tests of delivery rules, citation binding, minimal requests, prompt combinations and proposed factorial projections provide no additional confirmatory results. The four-condition design in [factorial.py](../experiments/structured_convergence_2/factorial.py) describes a proposed replay. Its projected validation count is not an observation count. The historical protocols under experiments retain their original wording, including references to private files and superseded plans. The final decisions above take precedence for interpretation.
