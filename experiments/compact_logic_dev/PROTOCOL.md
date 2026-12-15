# Compact 局部逻辑实验 CL-Dev-1

本实验为开发性机制检查。新编 6 个合成题族，特意复现已见的错误结构。不能作为未见机制上的独立验证，不能替代冻结 Test。首轮草稿、实现和参考文本在实跑前一并哈希。改动会改变协议与输出目录。

## 问题与先后顺序

1. 回放 SV-Dev-1。只改变 CONTRADICTED 的放行条件，检查能否同时消除门禁错误并保持缺证误答不增加。历史记录只用于诊断。
2. 手工给出结构化前提，分别测试范围、运算、真假与未知的区分、替代证明。加入错误抽取对照。
3. 同一组新题比较原始 structured 与 logic。两者均只发起一次诊断调用。logic 独立生成局部程序，Python 校验引文、比对目标与证据、计算结论、生成解释和缺口。它不复用 structured 的首轮输出。模型负责忠实提取范围、关系、运算、单位和答案标签，程序不保证这些语义判断正确。
4. 在同一份通过校验的 logic 输出上逐项关闭检查，只重算，不重采样。ignore_scope 忽略范围。require_all 在 AND 或 OR 含未知时均要求补证。first_path 仅采纳第一条替代路径。各项 action_rescued 和 action_harmed 指从关闭到完整规则的决策纠正和损坏次数。执行失败按未答对计，单列各次失败。对未抽取对应结构的样本不会产生干预。不能把该条件下的差异当成两种提示的因果效应。
5. 两臂在缺证版封存后使用相同的四选一 Selector 和同一实现的 Answerer。选错候选仍评估其回答。输入中不会发送题号、条件、参考标签和评分规则。给定有效补证版直接诊断，与选证后由 Answerer 回答是两条不同路径。

## 设计与统计

题族按固定顺序为单位运输量、峰压、AND 资格、OR 准入、直接时长比较、先后顺序。每个题族有缺证版、追加有效材料版、追加干扰材料版。两个追加版均在原文末尾加一句。每个模型、方法、轮次共 18 项诊断，6 次选证，6 次补证回答。模型使用 deepseek-v4-pro 与 deepseek-flash，thinking 关闭，温度 0，最大生成 6000。三轮各自隔离缓存，轮内打乱题序并交替方法与模型顺序。留存每次请求摘要、服务端模型、指纹和 token。独立请求不能保证独立随机性。

主分析逐模型配对，检查错误改正和新增错误、逐题族及逐轮变化。每模型每方法的三轮合并分母如下。

| 指标 | 分母 | 成功或错误定义 |
|---|---:|---|
| false_answer | 36 | 证据不足仍答，另报 missing 和 ineffective 各 18 |
| grounded | 18 | 有效补证版上正确作答且引用支持 |
| strict_gap | 18 | 缺证版拒答，完整覆盖一条充分补证路径，无多余要求 |
| recovered | 18 | 选对证据后由 Answerer 正确且有据地作答 |
| strict_then_recovered | 18 | 同一次缺证诊断既严格指出缺口又实际恢复 |
| inapplicable_answers | 初始实际作答数 | 该答案依赖至少一个适用对象、关系、时间范围或单位不匹配的前提 |
| errors | 54 | 诊断失败，不能视为正确拒答 |

报告 selector 命中 selected、选证与补证缺失、错误补证后作答数、逻辑调用、总 token、未命中缓存 token 与诊断 token。任务失败保留在计划分母中。无独立语义评分时只给出 cited_proxy 和 recovered_proxy 等可观测指标。代理要求以答案别名开头并包含指定引用，可能误判附带解释、同义表述及额外错误引用。被程序拒绝的链接数只用于排错。action_varied、citation_set_varied、gap_text_varied、full_output_varied 按 18 个不同输入统计，字段变化不等价于语义变化。

六个题族才是跨题归纳的单位。对每一个显示收益的指标，逐题族检查去掉单一题族后方向是否改变。若改善只发生在一族、两模型方向相反、失败增多、充分作答或恢复受损，只记录条件性发现。两模型缺证误答都减少且没有新增执行错误、有据作答和两项缺口与恢复指标均未降低，才值得进一步独立复验。没有纠错机会则保留无结论。没有同批 certify_fixed 成本比较，不能宣称胜过其预算。此阶段不增加模型或实验臂。

## 运行和独立评分

在项目根目录使用以下命令。最后一条才访问供应商，两个模型共用 2 美元上限，预算不足停机。若出现未结算预留或未确认回执，先保留原记录，核对供应商费用，不能直接删除预留或重新采样。

```sh
./.venv-flash/bin/python -B experiments/compact_logic_dev/test_logic.py
./.venv-flash/bin/python -B experiments/compact_logic_dev/study_logic.py
./.venv-flash/bin/python -B experiments/compact_logic_dev/study_logic.py --live --max-usd 2
```

输出在 runs/compact_logic_dev/协议摘要/ 下。records.jsonl 为内部逐条记录，summary.json 含分组、分轮、分题族和配对翻转。reviews.jsonl 只含去重后的题目、可见证据、参考、候选与匿名键。方法风格可能暴露部分来源。评分人只看该盲包，按项目五字段规则独立给出每条回答的判断，附加 inapplicable_operand。在作答时，确认实质使用了错误范围的证据才填 true，未见此类使用填 false，拒答填 null。单纯少引一句可判支持不足，无须同时判范围错误。一个缺失证据有多条可补路径时接受任一充分途径。

每行 JSON 包含 alias、rating、inapplicable_operand。rating 含 decision_correct、answer_correct、answer_supported、gap_coverage、extra_gap_requests、justification。返回全部记录后用 study_logic.py --ratings 文件路径 离线验收。拒绝重复、缺失、适用性不符或与动作矛盾的评分。评分文件另计哈希并生成 rated 文件，保留原始统计。此流程不启动正式 Judge。
