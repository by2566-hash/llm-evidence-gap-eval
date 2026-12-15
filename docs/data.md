# Data and provenance

## What downloads are necessary?

None for the [numerical replay](../replay/README.md). It uses anonymous outcome tables already in Git. These identifiers work within each study only. The table rows do not contain the original questions or answer keys.

For source-level research, obtain the materials under the applicable upstream terms. This project has no verified redistribution grant for the original text. The links and digests below document the sources used. We do not redistribute a substitute corpus.

| Source | Recorded version and scope | Use |
|---|---|---|
| [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) | A 30-record local subset from a [development mirror](https://github.com/thaitri2005/Secure-O-G-LLM-and-Knowledge-Graph/tree/main/data/2wikimultihop). The cache digest applies only to that subset. | Six Test families. Same-article distractors and sentence windows, up to 28 spans. |
| [MuSiQue](https://github.com/StonyBrookNLP/musique) | [MuSiQue-Full v1.0 dev at the recorded revision](https://huggingface.co/datasets/bdsaglam/musique/blob/3a67faebdd0ab06d1cdaec4bdebc5bba90ad2062/musique_full_v1.0_dev.jsonl). The answerable-only file is different. | Six Test families. Keep the source's 20 paragraphs before constructing variants and selecting distractors. Up to 55 spans. |
| [ConditionalQA](https://github.com/haitian-sun/ConditionalQA) | v1_0 training questions and documents. See [recorded identifiers](sources.json). | Three separate rule-probe families with complete documents. Six inputs, 18 method tasks. No model training. |

The SHA-256 values in [sources.json](sources.json) were checked against the local research files. For an independently obtained file, run `python3 scripts/check_source.py musique /path/to/musique_full_v1.0_dev.jsonl`. Use `conditional-train` or `conditional-documents` for the other full files. The verifier only reads the specified file. A digest match establishes byte identity, not permission to redistribute.

## Constructing the evaluation

1. Screen for an isolatable necessary premise, ambiguity, alternative proofs and overlap with development sources. The protocol used six development families and separate probe inputs.
2. Construct complete, incomplete, effective-repair and ineffective-repair views. Removing one fact must prevent recovery from visible text alone. The two static repairs shuffle evidence. The runtime repair appends to the original text.
3. Balance the effective option across four slots, three families per slot. Check surface shortcuts and cross-family leakage. Review the gap, choice and variants separately before committing the reference.
4. Verify the sealed diagnosis before exposing options. Preserve all failures, blocked dependencies and cache identities. Grade answers and submitted citations separately.

See the [pre-Test amendment](../Pre_Test_Protocol_Amendment_20261206.md). Source downloads alone cannot regenerate the exact benchmark. Manual curation, private mappings, approvals, cached responses, semantic reviews and grading receipts remain outside Git. A new selection or a fresh generation constitutes a different study. The two synthetic development panels use their own families and do not expand the Test denominator.
