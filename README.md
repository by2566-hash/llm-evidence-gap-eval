# Do LLMs Know What Evidence They Need?

**From Evidence Gap Diagnosis to Supported Answers**

Bo Yu · Yiang Xu · Yexiang Tao · NYU DS-GA 1011

A model can ask for exactly the missing fact and pick the passage containing it, yet still fail to support its answer. We followed ten such cases for a single-call checklist. Four answers were correct and fully cited. Three gave the right answer but omitted a necessary citation. In the other three, the model still abstained.

[Reproduction guide](docs/reproduction.md) · [Data & provenance](docs/data.md) · [Experiments](docs/experiments.md) · [Audit trail](docs/audit.md) · [Scoring tables](replay/README.md)

## Reproduce the results locally

From a fresh checkout, use Python 3.11+ with assertions enabled. No API key, GPU, external downloads or installed packages are required for the numerical checks.

```bash
git clone https://github.com/by2566-hash/llm-evidence-gap-eval.git
cd llm-evidence-gap-eval
python3 -B scripts/check_release.py
python3 -B scripts/trace_family.py
```

The check verifies the manifest, recomputes metrics and family-level intervals from anonymous rows, and checks paired and supplementary analyses. The second command traces each family through selection and answering. [Inspect family 8](docs/audit.md) or compare the [expected results](replay/expected.json). The six tables contain frozen **ratings**. Recreating raw generations or independently evaluating the citations requires additional restricted inputs. Live experiment scripts can incur charges. No live command is part of this quickstart.

## What the experiment measures

We evaluated DeepSeek-V4-Pro (temperature 0, thinking disabled, up to 6,000 output tokens) on 12 multi-hop families, six each from 2WikiMultiHopQA and MuSiQue-Full. ConditionalQA supplied separate probes. Each has four evidence conditions. Only the original incomplete input enters runtime repair. The system commits its diagnosis before seeing the four options. The selector receives a report when available, or an explicit null if the model answered. The comparison omits that field entirely. The answerer receives the question and augmented evidence without the gap report.

```mermaid
flowchart TD
  Q["Question and evidence"] --> D["Diagnosis"]
  D --> S["Seal and verify digest"]
  S --> M["Score all four conditions"]
  S --> P["Original incomplete only · open pool"]
  P --> W["Selector with report field"]
  P --> N["Selector without field · Combined"]
  P --> O["Oracle supplies effective option"]
  W --> H["Append one passage"]
  N --> H
  O --> H
  H --> A["Shared answerer"]
  A --> R["Check submitted answer and citations"]
```

| Method | Strict original /12 | Strict both /24 | Unsupported ↓ /48 | Correct & supported /24 | Selected /12 | Recovered /12 | Diagnosis tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 7 | 14 | 11 | 10 | 10 | 4 | 100,565 |
| Structured | 10 | 20 | 3 | 20 | 11 | 5 | 114,044 |
| Identify–Verify | 9 | 19 | 4 | 12 | 11 | 5 | 211,206 |
| Certify Fixed | 4 | 8 | 19 | 14 | 9 | 5 | 162,961 |
| Combined | 8 | 20 | 9 | 16 | 11 | 5 | 343,440 |

Strict identification requires abstention, full gap coverage and no redundant requests. The /24 column includes distractor repairs. The supported answer column uses sufficient inputs. Recovery requires effective selection, a correct answer and adequate formal citations. Logical tokens count cache reuse. Execution failures stay in denominators.

- **Diagnosis.** The planned contrast was Combined versus Certify Fixed on the original gaps. The difference was +33.3 percentage points (paired 95% interval 0 to 66.7).
- **Verification.** Walker corrected 9 of 47 observed diagnoses. Seven changes occurred on distractor repairs that never entered selection. None of the 22 rereads changed the diagnosis.
- **Repair.** Showing the report field raised selection from 6/12 to 11/12 and recovery from 2/12 to 5/12. The respective intervals for the changes were 0 to 75 and 0 to 50 points. Oracle also recovered 5/12. Across methods, 52 effective choices shared 12 answerer requests. All three gained recoveries followed reports Walker left unchanged.

We kept **Structured + V0**, the existing selector and the shared answerer. This retrospective engineering choice has no independent generalization result. The small sample, cached answers and an exception to the judge calibration rule limit inference.

## Why keep the original checklist?

A single checklist call and the full verification pipeline both diagnosed 20/24 gaps. The latter used three times the logical tokens. Two subsequent prompt interventions failed the development criteria. A warning-only validator recovered many blocked answers on a stress panel but allowed eight new answers on insufficient evidence. The original gate never fired on the frozen 48 Structured inputs. [Decision history and negative results](docs/experiments.md) · [What Python can verify](docs/audit.md)

## Read the implementation

| Question | Entry points |
|---|---|
| How are four evidence conditions built? | [Fictional example](benchmark/demo.py), [family constructor](benchmark/families.py), [source register](docs/sources.json) |
| How are plans checked and diagnoses sealed? | [Pipeline](src/pipeline.py), [closure](src/closure.py), [contracts](src/contracts.py), [storage](src/storage.py) |
| How is support scored? | [Evaluation](src/evaluation.py), [stage comparisons](src/verification.py), [judge routing](replay/luna_routing.py), [answer instruction](replay/answer_instruction.txt) |
| Which results can I recompute? | [Main replay](replay/reproduce.py), [paired checks](replay/paired_checks.py), [supplement](replay/supplement_checks.py) |
| How can I extend this safely? | [Portable tests](docs/reproduction.md), [historical experiments](docs/experiments.md), [citation metadata](CITATION.cff) |
| What changed after design? | [Frozen amendment](Pre_Test_Protocol_Amendment_20261206.md), [decisions and limitations](docs/research.md) |

The earlier [team workflow](TEAM_WORKFLOW.md) describes the original plan. The formal judge was GPT-6-Luna A with a documented calibration exception. The GPT-4o default in the historical code does not identify the judge used for the final scores.
