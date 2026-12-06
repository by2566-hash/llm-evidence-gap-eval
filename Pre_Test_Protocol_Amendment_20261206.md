# Pre-Test Protocol Amendment (Frozen `2026-12-06`)

- **Project**: NYU DS-GA 1011 Final Project — *Necessary Evidence Gaps, Verification, and Evidence Repair*
- **Protocol / Primary Model**: `VERSION = "step2.9"`, `deepseek-v4-pro` (`DeepSeek-V4-Pro`, `temperature=0`, `max_concurrency=1`), Calibrated Judge `gpt-4o-2024-11-20`
- **License Governance**: `LICENSE_STATUS = "UNKNOWN"` (strictly restricted to internal academic prototyping; no commercial rights assumed)
- **Frozen Prior to Any Test Inference**: Yes — locked under **Option B** before any frozen Test model execution (`$0` Test API spend at freeze time)

---

## 1. Locked Frozen Artifact Checksums (SHA-256)

All eight frozen Test/Probe inputs and reviewer packets are enforced programmatically by [run_frozen_test.sh](file:///Users/yubo/Documents/nlp%201011/final%20project%5D/scripts/run_frozen_test.sh) (Pre-flight Gate 1) against [frozen_manifest.json](file:///Users/yubo/Documents/nlp%201011/final%20project%5D/step2/preview_test/owner/frozen_manifest.json) (`8d1219a055c547e0136b79ae3d1b0a1dc8d4b77520b8011b2cb6e1bffdd5a0ed`):

| Artifact | Path | Bytes | SHA-256 |
| :--- | :--- | :---: | :--- |
| **Test Blind Cases** | `step2/preview_test/blind/cases.jsonl` | `242,591` | `ec6b32ce21dc6074f67fc7b18e2a6967f03580d6f77cc1b7480a53e47410a4a7` |
| **Test Post-Seal Pools** | `step2/preview_test/postseal/pools.jsonl` | `17,430` | `b6f7ee67a28b13111ba615046b2c0a6f539c2de760b2d141d2896dffe746f0ae` |
| **Test Private Key** | `step2/preview_test/owner/key.json` | `28,140` | `a299686fd3a56cca22b4920c790a85a8a8b17bba21cfeed2b45bff93ce0efee7` |
| **Probe Blind Cases** | `step2/preview_probes/blind/cases.jsonl` | `24,538` | `2b1bfc3d17936f9e247e835ebc56c4e000db971c258c60a0a8edf0c11b80b404` |
| **Probe Private Key** | `step2/preview_probes/owner/key.json` | `5,982` | `77c6cf8d7bd46c8b5f06072e0e127325336ca8998f0835f732fe7f17d60fc178` |
| **Blind Packet A (Send)** | `step2/reviewer_packets_test/A_first_pass.zip` | `21,184` | `8fd67b1203b08300dc67a07382ec076b00299a6a2e68df8b80e7d7dfc38c12ec` |
| **Blind Packet B (Send)** | `step2/reviewer_packets_test/B_first_pass.zip` | `21,296` | `5ab0fb1635f78e33c1e2314976269aa7668a744b418d33405c9d6042dc7967ff` |
| **Owner C Hold Bundle** | `step2/reviewer_packets_test/C_hold_followups.zip` | `137,625` | `121359144751fc0c2ef88cd04041cf4c7e2ff760d98270e5c116f10484068b37` |

---

## 2. Transparent Scope Amendments vs. Initial Proposal / Roadmap

1. **Benchmark Purity & Mechanism Decoupling**:
   - **Main 4-Condition Blind Test Pool (`n = 12` families, `48` blind cases)**: `6` `2WikiMultiHopQA` (`<= 28` spans, same-source single-sentence windowing) + `6` `MuSiQue-Full v1.0 dev` (`<= 55` spans, complete verbatim 20-paragraph contexts with `context_sha256` verified against `musique_ans` substitution, isomorphic distractor pools). All `12` families satisfy strict per-item surface shortcut gates (`< 1.0` on all 7 metrics; exact `3/3/3/3` answer slot balance; `0` option-title collisions with visible base paragraphs; `0` cross-split `connected_groups` overlap with Dev or Probes).
   - **Decoupled Untouched Full-Doc Rule Probes (`n = 3` families, `6` cases)**: `train-208` (negative control, `should_preserve_tree=True`), `train-1313` (`OR` statutory weight threshold, `32` spans), and `train-1824` (`31` spans) from `ConditionalQA`. Zero omitted negative units (`omitted_negative_units == []`), zero prior Dev model exposure, excluded from A/B 4-choice blind packets, evaluated qualitatively and structurally via `src.probe_eval` (`Planner→Reader` and `Reader→Walker` diffs, root invariance, and strict `allowed_mutable_nodes` scope enforcement).
2. **Scope Discipline (No Unimplemented Mechanism Claims)**:
   - `Reverse Alignment` (0 lines implemented) is explicitly excluded rather than retroactively fabricated.
   - `stream` vs. `batch` scheduling is reported strictly as latency/cost telemetry (`timings`) rather than a core accuracy claim.
   - **Zero-Inference-Cost 4-Rung Pre-Seal Causal Ladder**: To separate `certify_fixed` vs. `combined` confounders cleanly, `src.verification --ladder` deterministically extracts `certify_fixed → reader_only (initial) → reader_walker (before_reread) → combined (sealed)` on all 8 Pre-Seal diagnosis metrics from committed `stage3_walker.jsonl` traces (`$0` extra inference; Stage 5 post-seal `Selector`/`Oracle` applies only to sealed outputs).
3. **Quality-First Sample Sizing & Primary Statistical Reporting**:
   - Locked at **`12` Test + `6` Dev + `3` Full-Doc Probes** to preserve 100% double-blind A/B review + C adjudication integrity before the `2026-12-14` deadline.
   - Primary comparison: `combined --revoke-only` vs. `certify_fixed` on `gap_id_strict_incomplete` (`12` family clusters, deterministic group bootstrap `draws=1000, seed=1011`), co-reported with `gap_id_strict` (`24` insufficient cases), `unsupported_all` (`48` cases), and paired discordant counts (`left_only_1` / `right_only_1`).

---

## 3. Option B Blind-Integrity Execution Schedule & Hard Gates

- **Track 1 (`2026-12-06` → `2026-12-08`)**: After 15-min A/B calibration, Owner C sends ONLY `A_first_pass.zip` and `B_first_pass.zip`, logs receipt SHA-256s across `first_pass → selection → variants`, and locks `approvals.json`, `ORACLE_TSV`, and 5b-verified `references.jsonl` (using deterministic `remap_variant_rubric()` via `variant_span_map.csv`) by **`2026-12-08`**.
- **Track 3 (`2026-12-06` → `2026-12-07`)**: Independent GPT-4o judge calibration on `30` anonymized, five-dimension non-degenerate historical Dev outputs (`private/track3_dev_cal/`, zero AI pre-filled suggestions, isolated budget DB cap `<= $1.50`), gated by `src.calibration --min-kappa 0.75 --require-zero-applicability-disagreements --max-abs-bias 0.15`.
- **Track 2 (`2026-12-09`)**: **Zero Test inference is launched before Track 1 locks `approvals.json` & `ORACLE_TSV`.** On `2026-12-09`, `./scripts/run_frozen_test.sh` executes once end-to-end (~1 hour, isolated arm directories, WAL-safe cache sync, hard caps `$8.00` main / `$3.00` probes), followed by calibrated GPT-4o grading (`src.grading rate` with mandatory `--budget-db`/`--max-usd` and 5b appended-span hard lock) and automated Table 1/1b/2/3/4 compilation.
