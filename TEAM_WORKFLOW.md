> **Historical planning record.** For current results, review amendments and offline checks, see the [team guide](README.md). Do not restart these stages.

# DS-GA 1011 Team Progress & Execution Workflow

**Project**: *Necessary Evidence Gaps, Verification, and Evidence Repair* (`Protocol step2.9`)  
**License Governance**: `LICENSE_STATUS = "UNKNOWN"` (strictly internal academic prototyping; no commercial rights assumed)

---

## 1. Current Progress & Remaining Workflow

| 状态 | 阶段 | 负责人 | 核心内容 |
| :--- | :--- | :--- | :--- |
| **✅ 已完成** | **核心系统与 5 方法流水线** | **C** | 完成 5 种方法（`direct` / `structured` / `identify_verify` / `certify_fixed` / `combined`）、确定性证明树闭合与核验、封存后修复（Selector / Oracle）及自动裁判/一键出表脚本开发 |
| **✅ 已完成** | **正式 Test 题库构建与冻结审计** | **C** | 完成 12 道多跳正式题库与 3 道独立机制探针构建，通过跨题零泄题、表面捷径防呆、110/110 全套单测及 8 项 SHA-256 冻结预检，已生成 A/B 盲审包 |
| **▶ 下一步（立即）** | **0. 盲审规则快速对齐** | **C + A + B** | 约 10–15 分钟同步填表口径（仅据原文编号、不查外部资料、记录耗时至 `0.1 min`、逐轮解锁），对齐后立即分别私发第 1 轮包 |
| **⏳ 待推进** | **1. 盲审第 1 轮（缺口首轮）** | **A / B**（独立）<br>**C**（收件） | C 私发 `A_first_pass.zip` / `B_first_pass.zip`（12 题）；独立填完回传 `ratings.csv`（各自留底），谁先交完 C 登记 SHA-256 后立刻给谁发第 2 轮（A/B 互不等待） |
| **⏳ 待推进** | **2. 盲审第 2 轮（4 选 1 选项池）** | **A / B**（独立）<br>**C**（收发） | C 私发 `A_selection.zip` / `B_selection.zip`；对照第 1 轮底稿独立评估候选选项并回传，交回并登记 SHA-256 后立刻发第 3 轮 |
| **⏳ 待推进** | **3. 盲审第 3 轮（变体复核）** | **A / B**（独立）<br>**C**（收发） | C 私发 `A_variants.zip` / `B_variants.zip`（已打散段落序）；独立复核并回传，至此 A/B 盲审全部结束 |
| **⏳ 并行推进** | **裁判校准（与阶段 1–3 同步）** | **C** | 完成 30 条 Dev 匿名人工盲评并运行 GPT-4o Judge 校准，通过 Kappa（`>= 0.75`）、零适用性分歧与方向性偏置（`<= 0.15`）门控 |
| **⏳ 待推进** | **4. 裁决与审批冻结** | **C** | 汇总 A/B 三轮结果并裁决，锁定最终 `approvals.json`、评分参考 `references.jsonl`（5b 硬锁 + 运行期段号重映射）与 `oracle.tsv` |
| **⏳ 待推进** | **5. 正式冻结主实验 & 自动出表** | **C** | 运行 `scripts/run_frozen_test.sh` 一次性跑满 5 个隔离臂（`main_with_gap`、`selector_without_gap`、`oracle_recovery`、`probes_revoke_only`、`probes_allow_edit`），由已校准 Judge 评分并一键产出 Table 1–4 与延迟成本表 |
| **⏳ 待推进** | **6. 论文写作、误差分析与终稿提交** | **A + B + C** | 分工撰写论文正文、预注册修正说明、定性案例与误差分析、图表核对及全员终校提交 |

---

## 2. A/B Blind Review Protocol (Summary)

盲审按 **3 轮串行、逐轮解锁** 进行（防泄题，每人总耗时约 1.5 小时，可一口气做完；A 与 B 互不等待）：

1. **严格封闭世界**：两人独立完成，不互相讨论，不查外部资料或 LLM，仅依据当前文档的编号原文判断。
2. **引用精确**：成立事实需附当前版本句号编号（如 `[P2.S1]`）；缺失关系与最小补充证据分开写清；无其他合理解读请填 `N/A`（勿填 `no` 或 `/`）。
3. **先验暴露标注**：`prior_exposure` 未见过填 `NO`；仅有一般背景常识填 `No, general background only`；仅实际见过原题或答案时填 `YES`。
4. **耗时精确记录**：`minutes` 请用秒表精确记录至 `0.1 min`（如 `3.2`、`6.5`），不要按整数取整。

---

## 3. Repository Contents & Blind-Integrity Boundary

- **`src/`**: Core implementation — strict contracts & proof-tree DAG (`contracts.py`), deterministic bottom-up closure & walk validation (`closure.py`), 5-method pipeline & post-seal repair (`pipeline.py`), budget-capped ledger & API transport (`storage.py`, `model.py`, `flash_pilot.py`), CLI/batch runners (`cli.py`, `batch.py`), evaluation, causal ladder & probe structural auditing (`evaluation.py`, `verification.py`, `probe_eval.py`), and 5b-locked judge grading & calibration (`judge.py`, `grading.py`, `calibration.py`).
- **`scripts/`**: Frozen production runner (`run_frozen_test.sh`), post-review Oracle/rubric/Table 1–4 helper (`post_review_helper.py`), and Track 3 calibration assembler (`assemble_track3_cal.py`).
- **`tests/`**: Full automated verification suite (`110` tests covering closure, pipeline, verification ladder, probe scope/provenance, 5b judge locking, and preflight gates).
- **`Pre_Test_Protocol_Amendment_20261206.md`**: Pre-registered frozen SHA-256 commitment for all 8 Test/Probe artifacts and reviewer packets (zero questions or answers included).
- **Intentionally excluded via `.gitignore`**: Blind-review packets and private test keys (`step2/`, `private/`, `*.zip`), API secrets (`.env*`), local virtualenvs (`.venv*/`), third-party raw datasets (`step2/sources/upstream/`), and local SQLite run ledgers (`runs/`).
