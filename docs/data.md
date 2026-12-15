# Reproduction scope

Run `python3 -B scripts/check_release.py` for offline checks (standard library). The [source register](data.md) is optional. To run the model-free implementation tests in a fresh environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B scripts/check_team.py
.venv/bin/python -B -m benchmark.demo
.venv/bin/python -B scripts/check_experiments.py
```

The extended checks target macOS or Linux (the historical runners use fcntl). The two runners cover 66 and 39 tests respectively. The latter runs four groups with stub providers, blocks outbound connections and checks the E11 and E12 plan digests against the archived hashes. The test output includes simulated usage and budgets. It does not bill an account. The demo uses a temporary directory and a fictional example.

Use the scoped runners for this snapshot. The full historical test collection expects private local assets.

Run commands from the repository root. Use Python 3.11+ without optimization. The result snapshot contains only coded outcomes, counters and local numeric identifiers. The replay checks SHA-256 before computing counts and comparing the entire result to expected.json. It uses 1,000 paired draws of 12 families with replacement (seed 1011), retaining all variants in each sampled family.

| File under replay/data | Rows | Interpretation |
|---|---:|---|
| diagnosis.csv | 240 | Five methods × 12 families × four static conditions |
| reader.csv | 47 | Complete Combined trajectories before verification |
| repair.csv | 132 | 60 report-conditioned, 60 Oracle and 12 Combined without report |
| tasks.csv | 390 | 240 diagnoses, 132 repair tasks and 18 exploratory probes |
| e11.csv | 576 | 12 families × four inputs × two models × two prompts × three repeats |
| e12.csv | 384 | Eight families with the same factorial layout |

Tables overlap. Do not sum row counts as independent observations. Family identifiers are local to a study. The task ledger includes failures and blocked tasks. Logical calls and tokens count reuse. In the repair table, answerer and reuse are flags. Match the family and effective selection to study shared outcomes.

In the development files A denotes the original prompt and B the study-specific intervention. G counts supported correct drafts, K counts such drafts blocked by the checklist, O counts other delivery losses and D counts delivered successes. G = D + K + O. Development strict delivery checks proof completeness and polarity. It differs from the frozen strict gap metric.

## Boundaries

- The snapshot supports numerical replay. Raw source passages, prompts with private inputs, live responses, judge requests, reviewer identities, blind forms and ledgers are excluded. Regrading or rerunning inference requires owner-held material.
- The portable test runner prints all exclusions. Five test modules import packet or preview builders from step2. The priority3 dry run requires private receipts and review assets. ReviewImport in test_evaluation needs the private build workflow. The four Metrics tests in that module remain included. All original tests are retained for owner environments.
- The development runner omits two source-archive checks and eight interruption tests tied to historical receipts. Its plan checks reconstruct 288 E11 pairs and 192 E12 pairs. They do not repeat generation or semantic review.
- Scripts outside these entry points may require owner-only modules, including repeat for the Luna workflow and intake for AI review. Historical protocols are retained byte for byte for plan checks. Local archive paths in those files do not designate downloadable resources.
- The historical frozen shell entry and Track 2 resume helper are owner tools for a specific run. They need the original workspace and can issue paid requests. Never run them as a checkout smoke test.
- Keep historical protocol files intact. They describe the original plan and can contain machine-local paths. The public release omits source text, private snapshots and review materials. Keep them outside the public checkout.

## Inspect construction without a dataset download

After the [test setup](reproduction.md), run `python3 -B -m benchmark.demo`. It prints all four views of a fictional item and the held-out options for inspection. The [portable constructor](../benchmark/families.py) extracts the general construction and leakage checks from the owner workflow. Hand-selected source IDs, human review packets and private mapping files are not required for this example. The demo is not part of the 12 evaluated families.
