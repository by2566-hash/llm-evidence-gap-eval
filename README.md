# From Missing Evidence to Supported Answers

DS-GA 1011 · Internal team repository

Can a system identify a missing premise, choose the passage that supplies it, and cite enough evidence to support the resulting answer? We evaluate these decisions separately on 12 question families.

## Reproduce the reported counts

From the repository root with Python 3.11 or later, run the following offline command. No key, model download or external package is needed.

```bash
python3 -B replay/reproduce.py
```

The script checks the input manifest, recomputes the tables from de-identified scoring rows, checks them against [expected.json](replay/expected.json) and prints the results. It cannot independently verify the underlying semantic labels.

## Run the team test suite

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B scripts/check_team.py
```

Only dependency installation requires package access. The check runs the portable tests and result replay. Full unittest discovery additionally requires private fixtures. See [reproduction scope](docs/reproduction.md) for the exclusions and data dictionary.

## Read the results

| Method | Strict original /12 | Strict pooled /24 | Unsupported /48 ↓ | Effective choice /12 | Supported recovery /12 |
|---|---:|---:|---:|---:|---:|
| Direct | 7 | 14 | 11 | 10 | 4 |
| Structured | 10 | 20 | 3 | 11 | 5 |
| Identify–Verify | 9 | 19 | 4 | 11 | 5 |
| Certify Fixed | 4 | 8 | 19 | 9 | 5 |
| Combined | 8 | 20 | 9 | 11 | 5 |

The primary comparison was Combined against Certify Fixed on original gaps. Structured remains the single-call baseline. With Combined, showing the selector the report field raised effective choices from 6 to 11 and supported recoveries from 2 to 5. All three additional recoveries used reports unchanged by verification.

- [Research decisions and limits](docs/research.md)
- [Pipeline](src/pipeline.py) and [proof closure](src/closure.py)
- [Metrics](src/evaluation.py) and [verification traces](src/verification.py)
- [Pre-Test protocol amendment](Pre_Test_Protocol_Amendment_20261206.md) and [historical team plan](TEAM_WORKFLOW.md)

The historical plan predates the final judge decision. No new reviews or live runs are requested. Live CLI, pilot, frozen run and resume commands can incur charges. Keep private data, credentials, reviewer records and manuscript drafts out of Git. Source redistribution rights remain unresolved.
