# NLP 1011 · Step 2 交接

2026-12-01，运行版本 step2.5。8 个开发 family 中，电影、监护人和德国统一三题已完成负责人层面的样例讨论。A/B 双审与 C 裁决通过数为 0。已交付五方法、选证、修复、评分和敏感性分析的离线实现，真实模型的指标与裁判一致性待实测。

首轮线上记录（step2.2）：Sylvester 删证输入上，Direct 和 Identify-then-Verify 均封存 ABSTAIN。Structured 的事实引用有两个编号未列入诊断总引用。固定 Certify 和 Combined 共享同一份缺少 children 的 AND 计划，均在 Planner 输出校验时停止。5 个实际请求的高峰价预算记账为 US$0.0069582。step2.3 在两处提示中明确字段约束，保留原校验及原运行记录；新提示待线上复验。

step2.3 的两次线上运行均有四法封存。Direct、Structured、Identify-then-Verify 拒答；Certify-Fixed 引用 P14.S1、P6.S5、P15.S1 作答 Medieval Latin。Combined 在 Reader 的引用绑定字段校验处停止，未留下 Walker 核验结果。以上为同一开发输入的复跑。预算账本按高峰价累计 0.0104982 美元已回传用量及两笔各 0.3217728 美元的未结预留。step2.4 明确 Reader 依赖字段，修复早期路径校验失败时遗漏流尾用量的问题；只够一笔预留时串行调度请求。保留原预留，实际扣费以供应商账单为准。60 项离线测试通过，新提示尚待线上复验。

step2.5：在 step2.4 线上 Reader 已产出有效快照，Walker 的原始文本质疑 P15.S1，却回显输入并返回无效 JSON。现将引用核验改为返回 actions：逐条给出原 links 索引、节点、句号编号、动作和理由。程序验证后在原快照上应用，涉及结构修订时仍独立复核。已在真实 Reader 快照上用手工指定动作验证 ANSWER → ABSTAIN，保留 P14.S1 和 P6.S5；62 项离线测试通过。新 Walker 实际会选择何种动作及最终封存状态尚待同题线上复验。

## 从哪里开始

Bo 保管工程包、[负责人预览](step2/NLP1011_Step2_Review.html)和 [C 后续材料](step2/reviewer_packets/C_hold_followups.zip)，内含来源、条件对应或预期答案。A 与 B 各自领取 [A 首轮包](step2/reviewer_packets/A_first_pass.zip) 和 [B 首轮包](step2/reviewer_packets/B_first_pass.zip)。首轮包内有同三题的匿名材料及空白 CSV，各自独立填写，注明先前接触并引用材料编号。C 收齐两份首判后，按包内说明依次发选证和其他材料版本，记录每个用途的裁决。后续再次看到同题属于复查。本批全部留在开发集。

## 离线验收

Python 3.11+ 与 Pydantic 2。验证环境为 Python 3.12.14 / Pydantic 2.14.3。数据和报告的构建只需 Python 标准库。在解压后的根目录运行：

```bash
python3 -m pip install -r step2-requirements.txt
python3 step2/build_preview.py --resample
python3 step2/render_review.py
python3 step2/build_reviewer_packets.py
python3 step2/check_movie_example.py
python3 -m unittest discover -s tests -v
python3 -m src.evaluation --key step2/preview/owner/key.json --split development --compare direct combined
```

电影示例在四份真实材料上**手工指定证明图与引文匹配**。完整、删证、补正、补错四个版本分别得到作答、拒答、恢复作答、拒答。两份缺证输入保留相同的三项有据事实。另有 [五阶段夹具轨迹](step2/offline_example/)，记录五种方法 × 四个条件的协议运行，以及选证与重答分别落盘的两个事件。评估命令在无人裁决时输出 8 个开发候选、0 个计入主表，率值为 null。

测试覆盖五种方法 × 四种材料条件的协议演练、从缺证到补入一段再答、真实异步调度时序、模拟 SSE 截断、SQLite 重放、权限与封存、实体绑定、分支冲突、日期比较、数据重建及替代证据。测试 transport 输出预先编写的响应，语义表现须由真人与正式模型另测。

## 五种方法共用的入口

| CLI 名称 | 当前操作 | 如何比较 |
|---|---|---|
| direct | 一次判断，返回作答或拒答、证据、缺口和解释 | 单次调用基线 |
| structured | 一次调用逐项检查平面必要条件，核对引用，再给整体判断 | 检验显式清单 |
| identify_verify | 先产出缺口和初判，再看同一篇原文复核 | 简化的 Identify-then-Verify，保留复核前输出 |
| certify_fixed | 仅由问题规划固定证明图，链接到当前材料，Python 执行合取、析取和推导 | 固定上下文改编，原论文有检索和独立的实体检查流程 |
| combined | 复用问题规划，Reader 读原文逐路径流出，Walker 核验；闭合失败可全案再复读一次 | 记录 Reader、核验后、复读后三份结论 |

`src/contracts.py` 对每层使用显式字段白名单。Planner 仅接收 question。章节标题本身属于原文，可用于实体绑定。模型可以判断某句话是否蕴含某个命题；程序核对的是引用是否存在、引文是否确切、上游绑定值是否一致、推导是否许可。严格匹配原文仍可能误判语义，需要在开发集抽检实体、关系、作用范围及日期规范化。

`src/closure.py` 只执行有界、无环证明图。LOOKUP 状态含 SUPPORTED、CONTRADICTED、UNKNOWN、UPSTREAM_BLOCKED；同一命题上的冲突另保留为 CONFLICTED。陷阱位于证据边。AND 投射被指定子项的值，OR 汇集可行路径，DERIVE 支持求和、差、数值比较、ISO 日期先后及相等检查。叶节点须提供由现有输入解析出的绑定。明确作用于同一目标值的反证可阻止另一条已闭合路径。法规优先级、单位换算、条件答案语义等超出此版本可执行算子的情况，需要显式建模或由审阅者保留待判。当前运算采用 DAG 格式，旧讨论用 JSON Schema 保持其历史版本，二者不能直接互换。

`src/pipeline.py` 默认用 NDJSON 一行一个完整快照、每题最多 8 条路径、最多 3 个并发 Walker。Reader 使用文本流输出多行 JSON，其余步骤使用单个 JSON 对象。提前启动在流结束、全部替代路径都核验后才承诺最终结论。批模式保留相同请求，仅改变调度。为识别模型或网络错误，错误独立记账。每题一次可选复读可为开放叶节点补充新证据，核验已撤销的链接不可原样恢复。Walker 权限实验中，两臂对于未变的节点采用相同的撤回规则，开放结构的臂须提交当前文本引用与修订理由。

## 供应商与首个真实请求

工程预设为官方 DeepSeek `deepseek-flash`，标签 `DeepSeek-V4.1-Flash-1017`；真实响应另记服务端模型名。请求显式关闭 thinking 并设 temperature=0。12 月 1 日 Bo 已确认 Flash，首轮 1 道开发题 × 5 法合计最多 US$1；同次比较五法共用已确定的服务商、模型和模式。OpenAI Judge 的工程配置为 `gpt-4o-2024-11-20`。[DeepSeek 模型](https://api-docs.deepseek.com/quick_start/pricing/) · [Thinking 参数](https://api-docs.deepseek.com/guides/thinking_mode/)

首轮在项目根目录运行 `python -m src.flash_pilot`。入口只读取 Sylvester 的一个盲输入，运行五法首诊，研究用途为开发调试。凭据从环境变量 `DEEPSEEK_API_KEY` 读取。预算账本固定在 `runs/flash_pilot_01/budget.sqlite3`，重跑继续使用同一账本；保留它以继承已发生和未确认的费用。按 Flash 高峰未命中价逐请求预留整个上下文和输出上限，收到完整用量后按高峰价释放差额。首轮不运行选证和 Judge。

通用 CLI 会发起真实请求。配置好环境变量后，从已裁决的开发题中传入真实的 case ID 和路径。示意命令使用占位符：

```bash
python3 -m src.cli --cases "$BLIND_CASES" --case-id "$DEV_CASE_ID" --method all --out runs/pilot
python3 -m src.cli --cases "$BLIND_CASES" --case-id "$DEV_CASE_ID" --method combined --from-stage2 "$READER_KEY" --revoke-only --out runs/pilot
```

首条命令的 combined 记录返回 reader_key。选证实验使用预定 Incomplete 案例，追加 `--pool PATH`，无解释臂追加 `--without-gap`。两个设置的结果分目录存放，同臂需要的原始材料、模型和配置保持相同；也可以共用已封存运行再分别导出对应尝试。Oracle 运行追加 `--pool PATH --oracle-option-id ID`。该 ID 由 C 的私有裁决提供，只在封存后生效。Oracle 与自选共用同一重答器。

## 本轮关键验收

- **改树。** 根节点 ID 与原命题固定。内部结构改动需引用原题或材料，再由同一主模型另一次隔离调用复核目标、适用范围及所有提议链接。被拒后退回原 Reader 快照，按仅撤回规则重核。复读给已修订路径添加证据时，也复核补充后的结果。每笔额外请求进入调用账本；语义复核的可靠性与实际费用须在 Dev 测量。
- **缺口。** 新拒答封存已知事实及引用、未解关系、足以推进的证据。保留 AND 与 OR，拒答中仍可见有据的部分。旧五字段封存仍可读取。每条诊断、选证、重答分别标记成功、错误、阻塞或未请求。
- **电影题。** 四选项均取同一上游题的原句。正确项为 113 字符，同名导演的从业经历段为 166 字符。正确选项长度处于中间；现有词汇重合规则仍能命中，因此保留 `lexical_overlap_hit` 预标。监护题预标充分性歧义；德国统一题可评日期和引文，四跳必要性须单独举证。

## 从人工裁决到成对结果

先用 C 包的填写说明收回 A/B 的原始表和 C 的按用途裁决。审批 JSON 的 `key_sha256` 为冻结 `key.json` 的文件字节 SHA-256，`batches` 中一项引用同批三阶段回表。所有引用路径相对于该 JSON。字段示例：

```json
{
  "key_sha256": "<冻结的 owner/key.json 字节哈希>",
  "batches": [{
    "crosswalk": "crosswalk.csv", "adjudication_c": "adjudication.csv",
    "review_a": {"first_pass":"A/first.csv","selection":"A/selection.csv","variants":"A/variants.csv"},
    "review_b": {"first_pass":"B/first.csv","selection":"B/selection.csv","variants":"B/variants.csv"}
  }]
}
```

对已经采集的 Dev 首轮输出，程序按获批指标、条件、预定样本和共享来源分组计算。全体获批题构成主表；移除带预标风险的题后另报分母、各方法差值及成对区间。分母为零或仍待评分的数值显示为 null。共用同一主模型的不同调度与选证配置分别作为一臂。下例中的路径为团队完成相应材料后使用的文件名。

```bash
python3 -m src.evaluation --key step2/preview/owner/key.json --split development --approvals private/approvals.json --runs runs/pilot --compare direct combined --rating-requests private/jobs.jsonl
python3 -m src.grading inspect --jobs private/jobs.jsonl --cases step2/preview/blind/cases.jsonl --pools step2/preview/postseal/pools.jsonl --references private/references.jsonl
```

C 按原题及**实际所补选项**准备私有 reference。每行结构为 `{"case_id":"…","option_id":null,"reference":{"expected_action":"ABSTAIN","acceptable_answers":[],"missing_requirements":["…"],"evidence_rubric":"…"}}`。补证行使用实际 option ID；若补入无效证据，按修复后材料本身定标。`inspect` 可离线检查评分材料及编号。`rate` 使用相同参数并追加 `--cache-dir runs/judge`，会调用独立 Judge；将其 JSONL 输出保存为 `private/judge.jsonl`。在真实 Dev 输出上安排独立人工评分，将裁决结果按相同任务 key 保存为 `private/human.jsonl`，然后运行：

```bash
python3 -m src.calibration --jobs private/jobs.jsonl --human private/human.jsonl --judge private/judge.jsonl
python3 -m src.evaluation --key step2/preview/owner/key.json --split development --approvals private/approvals.json --runs runs/pilot --ratings private/judge.jsonl --compare direct combined
```

校准分项报告一致数、分母、κ、评分适用性分歧与缺交记录。裁判与人工评分的一致性需要真实样本，离线测试只验证计算。主表及敏感性表的区间以共享来源组为重采样单位；两个子集的规模和任务构成随裁决变化，应同时阅读。

`python3 -m src.verification --help` 提供核验净增益的独立入口。传入同一运行目录、私有 key 与审批清单，以 `--method identify_verify` 比较初判与复核；以 `--method combined` 分别比较 Reader 初判、Walker 后、原文复读封存后。用 `--rating-requests` 生成同格式的评分任务，再用 `--ratings` 加入得分，输出错→对、对→错等四格原始数和全部预定样本上的净增益。未取得所需轨迹或评分时，保留缺失数量及原因。

SQLite 持久化已完整收到的回复、封存记录和各阶段快照。CLI 导出五个阶段的 JSONL，另写每次调用尝试、耗时、用量和缓存命中。请求键覆盖供应商、模型配置、完整消息、输出模式、上限及版本。凭据由环境变量注入。seal 同时绑定首轮结论、输入和运行身份。哈希用于发现意外变更；拥有数据库写权限者仍可重写内容。本机复用同一份已完成的调用可逐字重放。中断的请求或多个进程争抢同一未命中请求仍可能在服务端发生费用。多进程应分配不交叠的案例。延迟分析须使用实际线上未命中的计时，报告每条路径的 ready/verified 和端到端耗时。

## 接下来的实验顺序

1. 三道开发题已准备单独的 A/B 首轮包。依次完成独立首判、选证、四条件复核与 C 裁决。四个条件属同一 family。按政策原文、同题摘要、共享子问题或支持文档的关联组分开发与测试。八道已展示题只用于开发。
2. 对少量已裁决开发题做真实端点试跑。记录每方法、每案例的调用数、输入、输出、缓存计费、错误和延迟。按观察用量外推预算。若要声称结构带来独立增益，加做同模型近似等调用或等 token 的 Direct+复读基线，或把主表结论限定为整条流程的成本与效用。
3. 同模型、同盲输入先跑五方法。按完整、删证、正确修复和无效修复分报 gap、选证、恢复、越证作答与不必要拒答。标清分母、覆盖率、格式错误、oracle 与端到端修复。按 family 成对统计。
4. 按开发结果选一至两项机制对照，先冻结规则再看测试标签。Selector 对照仅改变封存缺口说明；Walker 两臂复用完全相同的 Reader 快照。流式启动时机为附加分析。已看到的测试结果只能用于明确标注的探索性分析。

## 论文核对

- Certify 表 4 的 80.0% 与 56.7% 对应 8B Reader 使用证明材料与整池材料的回答正确率。实体锚定带来的 4–13 个点对应大检索库中经核验配对的决策准确率。两处结果的实验条件和分母不同。[论文](https://arxiv.org/abs/2610.34684)
- Knowing What’s Missing 使用 Identify 与 Verify，并讨论多次采样的一致性。该文使用 GPT-4o 验证缺失信息。此工程将方法臂复核与最终盲评拆成两个角色。[EACL Findings](https://aclanthology.org/2026.findings-eacl.217/)
- S2G-RAG 在检索回路中使用结构化缺口。本文四候选固定池只改变 Selector 接收的解释，更便于隔离提示信息的作用。[ACL](https://aclanthology.org/2026.acl-long.1185/)
- ProgramFC 将复杂核查拆为可执行子任务，为划分引用查找与确定性推导提供了参考。[ACL](https://aclanthology.org/2023.acl-long.386/)
