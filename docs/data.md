# Data and provenance

## What downloads are necessary?

None for the [numerical replay](../replay/README.md). It uses anonymous outcome tables already in Git. These identifiers work within each study only. The table rows do not contain the original questions or answer keys.

For source-level research, obtain the materials under the applicable upstream terms. This project has no verified redistribution grant for the original text. The links and digests below document the sources used. We do not redistribute a substitute corpus.

| Source | Recorded version and scope | Use |
|---|---|---|
| [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) | A 30-record local subset from a [development mirror](https://github.com/thaitri2005/Secure-O-G-LLM-and-Knowledge-Graph/blob/8060ac8cebb1153d7b8318659ac53ff030ab4cad/explorations/kg-builder/data/benchmarks/2wiki/2wiki_30.json). The cache digest applies only to that subset. | Six Test families. Same-article distractors and sentence windows, up to 28 spans. |
| [MuSiQue](https://github.com/StonyBrookNLP/musique) | [MuSiQue-Full v1.0 dev at the recorded revision](https://huggingface.co/datasets/bdsaglam/musique/blob/3a67faebdd0ab06d1cdaec4bdebc5bba90ad2062/musique_full_v1.0_dev.jsonl). The answerable-only file is different. | Six Test families. Keep the source's 20 paragraphs before constructing variants and selecting distractors. Up to 55 spans. |
| [ConditionalQA](https://github.com/haitian-sun/ConditionalQA) | v1_0 [training questions](https://github.com/haitian-sun/ConditionalQA/blob/77bd295952daf415548b3244db10880d3d55cfe0/v1_0/train.json) and [documents](https://github.com/haitian-sun/ConditionalQA/blob/77bd295952daf415548b3244db10880d3d55cfe0/v1_0/documents.json). See [recorded identifiers](sources.json). | Three separate rule-probe families with complete documents. Six inputs, 18 method tasks. No model training. |

The SHA-256 values in [sources.json](sources.json) were checked against the local research files. For an independently obtained file, run `python3 scripts/check_source.py musique /path/to/musique_full_v1.0_dev.jsonl`. Use `conditional-train` or `conditional-documents` for the other full files. The verifier only reads the specified file. A digest match establishes byte identity, not permission to redistribute.

### Verifying the 2Wiki subset

The mirror file is `2wiki_30.json`. The local cache contains the same 30 records in the same order, with different JSON formatting. The register records the downloaded bytes under `upstream_sha256` and the formatted cache under `sha256`. Neither digest applies to the full 2WikiMultiHopQA development split. To check a downloaded copy from the repository root, use Python 3.11+:

```bash
python3 -B - /path/to/2wiki_30.json <<'PYTHON'
import hashlib, json, sys
from pathlib import Path

r = json.loads(Path("docs/sources.json").read_bytes())["2wiki-cache"]
raw = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(raw).hexdigest() != r["upstream_sha256"]:
    raise SystemExit("Mirror SHA-256 mismatch")
records = json.loads(raw)
cache = (json.dumps(records, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
if len(records) != 30 or hashlib.sha256(cache).hexdigest() != r["sha256"]:
    raise SystemExit("Cache SHA-256 mismatch")
print("Verified 30 records and both encodings")
PYTHON
```

For an existing formatted cache use `python3 -B scripts/check_source.py 2wiki-cache /path/to/twowiki_mirror.json`. The pinned links identify accessible copies of the recorded files. They do not date the original download.

## Constructing the evaluation

1. Screen for an isolatable necessary premise, ambiguity, alternative proofs and overlap with development sources. The protocol used six development families and separate probe inputs.
2. Construct complete, incomplete, effective-repair and ineffective-repair views. Removing one fact must prevent recovery from visible text alone. The two static repairs shuffle evidence. The runtime repair appends to the original text.
3. Balance the effective option across four slots, three families per slot. Check surface shortcuts and cross-family leakage. Review the gap, choice and variants separately before committing the reference.
4. Verify the sealed diagnosis before exposing options. Preserve all failures, blocked dependencies and cache identities. Grade answers and submitted citations separately.

See the [pre-Test amendment](../Pre_Test_Protocol_Amendment_20261206.md). Source downloads alone cannot regenerate the exact benchmark. Manual curation, private mappings, approvals, cached responses, semantic reviews and grading receipts remain outside Git. A new selection or a fresh generation constitutes a different study. The two synthetic development panels use their own families and do not expand the Test denominator.

## Inspect construction without a dataset download

After the [test setup](reproduction.md), run `python3 -B -m benchmark.demo`. It prints all four views of a fictional item and the held-out options for inspection. The [portable constructor](../benchmark/families.py) extracts the general construction and leakage checks from the owner workflow. Hand-selected source IDs, human review packets and private mapping files are not required for this example. The demo is not part of the 12 evaluated families.
