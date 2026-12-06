# LLM Evidence Gap Eval

DS-GA 1011 final project. This code evaluates whether a language model can answer from supplied text, recognize missing evidence, and revise a diagnosis after receiving additional evidence.

## Local setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -q
```

The offline suite uses fictional examples and scripted model replies. It covers five inference methods, evidence linking, Walker actions, scoring, and budget controls. The five methods also completed first-pass diagnosis on one development input using a live model. Formal comparison follows human adjudication.

## Running an example

With your own `DEEPSEEK_API_KEY` set in the shell, the following command runs all five methods on a fictional example. It uses a local US$1 reservation ledger and writes traces under `runs/flash_demo/`. Keep that directory to carry the reservations and cache across retries.

```bash
.venv/bin/python -m src.flash_pilot
```

The general CLI accepts a JSONL input whose rows contain `case_id`, `question`, and a list of numbered `sentences`. Run `.venv/bin/python -m src.cli --help` for model, method, and repair options. The general CLI makes real model calls with configured credentials.

## Methods

| Method | First-pass diagnosis |
| --- | --- |
| Direct | Decide from the question and supplied text |
| Structured Checking | Check a flat list of necessary requirements before deciding |
| Identify-then-Verify | Propose a diagnosis, then verify it against the text |
| Certify-Fixed | Plan proof requirements, link evidence, and evaluate the fixed graph |
| Combined | Plan, read, check citations with Walker, and reread unresolved gaps |

The evaluation modules compare complete, incomplete, effective-repair, and ineffective-repair inputs. They track answer support and abstention along with evidence selection and recovery.

## Review workflow

Each reviewer gets an individual packet and sends the completed form directly to the adjudicator. Keep blind inputs, follow-up materials, answer keys, completed ratings, model traces, and credentials in local or adjudicator-controlled storage. Use this repository to discuss methods and report aggregate progress.

See [TEAM_WORKFLOW.md](TEAM_WORKFLOW.md) for current project progress and the 3-round blind review workflow, and [Pre_Test_Protocol_Amendment_20261206.md](Pre_Test_Protocol_Amendment_20261206.md) for the pre-registered frozen SHA-256 artifact commitments.
