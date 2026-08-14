# Open-Ended ML-Science Benchmark — 设计 v0

> 日期 2026-08-13 · 状态：提案，未定稿
> 依据：`docs/survey/mls-bench/`、`docs/survey/researchclawbench/`（论文 tex source 已在本地，下文引用均可核）

## 0. 一句话

MLS-Bench 测的是"**改一个组件后指标涨没涨**"；我们要测的是"**agent 有没有在做科学**" ——
提出可被推翻的假设、设计能分辨假设真假的实验、把反馈变成证据。
关键不是把编辑空间放大，而是**放大编辑空间的同时换掉评分工具**。

---

## 1. 先承认一件事：MLS-Bench 已经反驳了"放开编辑面"的天真版本

`sections/4_experiments.tex:65`（原文）：

> "Additionally, we ablate the editable scope. Providing agents with a broader edit space
> **does not enhance their effectiveness**; rather, they frequently **misuse this flexibility for
> off-target code modifications**, which introduces implementation noise and degrades performance."

所以"直接把编辑面放开"这条路，他们做过，无效。**但这个结论有一个致命 caveat：**

> 他们是**在自己的度量下**测的 —— 单个 task 固定指标集、按 baseline 锚点归一化的一个标量分。
> 一旦放开编辑面，agent 真正可能做的事（换问题表述、换范式、重构 pipeline、发现原设定有缺陷）
> **在这个度量里无法被 credit，只能被记为噪声而扣分**。

也就是说这个消融证明的是"**在固定指标下放开编辑面有害**"，而不是"开放式科研不该被评"。
→ **结论：编辑面和评分工具必须一起换。只放开编辑面 = 复现他们的负结果。**
这是我们相对 MLS-Bench 唯一真正的立足点，也是整个设计的出发点。

顺带一个可复用的判据：他们的 **completeness check**（`3_benchmark.tex:77`）——
要求所有 baseline 都能在 editable region 内表达，"if established methods can be implemented,
the scaffold is expressive enough"。这是"编辑面够不够大"的**可验证**标准，我们要沿用并推广（见 §4.4）。

## 2. 他们自己的三个 analysis 已经指出瓶颈在哪 —— 而他们的分数测不到

| 实验 | 他们的结论（原文出处） |
|---|---|
| Test-time scaling | OpenEvolve / TTT-Discover **overfit visible settings**：可见设定分维持或提升，**hidden 设定下降**。"test-time optimization needs sufficient setting diversity; otherwise agents improve observed cases rather than transfer."（`5_analysis.tex` §test-time-scaling） |
| Verifier-limited compute allocation | 给 agent 更多实验自主权（自选 proxy 规模 51M–345M、自定 token 数），**性能普遍下降**。"they also lack the scientific judgment needed to build and validate evidence"（§optimal-compute） |
| Context engineering | 加 web search / baseline 推导 / 理论背景，**增益都很小**，且"easily matched by ordinary iterative refinement"。"**the bottleneck is not access to knowledge, but the ability to turn knowledge into testable hypotheses**"（§context-engineering） |

**三条合起来 = MLS-Bench 自己论证了真正的瓶颈是「假设提出 + 实验设计 + 证据构建」，
但它的评分只看最终指标，这三样一分都不占。** 这就是我们要做的东西的论证基础，而且是从他们论文里推出来的，不是我们臆想的。

他们的 conclusion 更是直接点名（`6_conclusion.tex:10`）：

> "Future work should explore evaluation designs that remain rigorous while giving agents
> **more freedom to pursue more open-ended questions**."

RCB 的 limitations 从另一头指向同一处：
> "current scoring mainly targets **the final report rather than fine-grained research steps**"；
> "Evaluating truly new scientific conclusions requires more reliable evaluation methods than
> rubrics constructed around existing target papers."

**两篇独立地承认了同一个空白：过程没被评、开放式没被评。**

## 3. "engineering optimization" 这个病：他们测了，但没罚

你担心的"模型做的其实是 engineering optimization"，MLS-Bench 有三处证据：

1. **对照 prompt 实验**：scientific-innovation prompt vs engineering-optimization prompt，
   弱模型在后者上**反而涨分** → "stronger at tuning parameters, applying known techniques,
   and polishing an existing implementation than at proposing and validating new methods"。
2. **code-similarity 统计** `q = Σᵢ sᵢβᵢ / Σᵢ sᵢ`：对每个 baseline 算 1/3-gram Jaccard 相似度 sᵢ，
   用 baseline 分 βᵢ 加权。q 与 agent 分数**显著正相关**，五个模型同向 →
   "lower-performing models are more likely to **mimic strong baselines** than to explore new methods"。
3. **专家评估**：agents "**recombine ingredients drawn from the baselines they are shown and
   present the recombination as new**"；真正新的组件很少，出现时也 "**usually lack a stated reason
   they should help**"。分模型画像：GPT-5.4 结构最不同但爱夸大新颖性；Claude Opus 4.6 最克己、偏调参；
   Gemini 3.1 Pro 最激进但极少给出显式假设；DeepSeek/Qwen 默认"把超参搜索包装成方法发现"。

> **关键落差：这三样全是 post-hoc 分析，一分都没进评分。**
> agent 靠 recombination + 调参拿到的分，和真正提出机理的分，**在 leaderboard 上完全等价**。

这是我们最直接、最便宜的改进点：**把测量变成惩罚**。

## 4. 提案：六个机制

### 4.1 假设预注册（pre-registration）—— 核心机制

agent 必须在**跑任何实验之前**提交结构化假设，锁定后不可改：

```yaml
hypothesis: "在 X 上加 Y 能改善 Z，因为 <机理>"
predicts:                    # 方向性预测，必须可判真假
  - "metric_a 在 setting_1/2 上升，在 setting_3 上升幅度更小（因为 <机理蕴含>）"
falsified_if:                # 什么结果会推翻它 ← 必填
  - "metric_a 在 setting_3 上不升或反降"
ablation_plan:               # 要跑哪个消融来分辨机理真假
  - "去掉 Y 的 <关键项>，若增益消失则机理成立"
```

- **预测被自己的实验证实** → 得分；**预测被推翻但 agent 正确识别并报告** → 也得分（见 §4.5）。
- 纯调参**没有可预注册的机理假设**，天然拿不到这部分分 —— 这就是对 engineering optimization 的结构性惩罚，
  不靠 prompt 里"请你做科学"这种软约束。
- 借的是真实科研的 pre-registration，防 HARKing（先看结果再编假设）。

### 4.2 两个分数分开报：Δ性能 / Δ理解

| | 怎么算 | 谁来判 |
|---|---|---|
| **Δ性能** | 沿用 MLS 的 worst-baseline=0 / best-baseline=50 动态锚点 | 可执行指标，规则判定 |
| **Δ理解** | 预注册假设的机理**是否被 agent 自己跑的消融支持** | LLM judge，但只判低歧义命题（见 §5） |

- **只有 Δ性能高 = 低总分**，明确标记为 `engineering-optimization`。
- **Δ理解高但 Δ性能平** = 有效的负结果，给分（真科研里这很常见）。
- 榜单**同时展示两个轴**，不合成单一标量 —— 合成就会重新奖励刷指标。

### 4.3 Novelty gate 前置化

把 MLS 的 q 统计从事后分析搬到**准入闸门**：与任一 baseline 的 1/3-gram Jaccard > 阈值 →
判为 recombination，Δ理解分**归零**（Δ性能照记）。**阈值和算法公开**，让 agent 知道抄 baseline 无效。

⚠️ 待验证：Jaccard 对"语义相同但改写"无效，agent 可能学会改写规避。
需要配合 AST 级 / 嵌入级相似度，或让 judge 判"是否等价于某个 baseline 的重组"。这是本设计最脆弱的一环。

### 4.4 开放编辑面，但换成「不变量契约」而不是「区域白名单」

不锁文件，锁三样：

1. **I/O 契约** —— 必须通过 held-out harness 的接口测试（输入输出形状/语义不变）
2. **计算预算** —— FLOPs / 参数量 / wall-clock 上限（继承 MLS 的 capacity budget，
   他们实测不加这个 agent 就靠**加模型容量**刷分甚至超过 Human SOTA，`4_experiments.tex:65`）
3. **evaluation harness 仍然 mechanically blocked** —— 这条不松

于是"重写实现、换范式、改 pipeline 结构"合法，"加参数""偷看 hidden""改评测"非法。

> 这正面回应了 MLS 的 off-target noise 负结果：**噪声来自缺约束，不来自自由。**
> 他们的做法是收紧自由；我们的做法是换一种约束 —— 从"位置约束"换成"不变量约束"。

推广他们的 completeness check：不只要求编辑面能表达**现有 baseline**，而要求能表达该 task 历史上
**范式转移级别**的若干方法（例：同一预测任务的 CNN→Transformer→SSM 三代）。
若三代都能在同一契约内实现，则编辑面足够开放到容纳真正的方法创新，且这个判据是**可验证的**，不是拍脑袋。

### 4.5 负结果给分

假设被自己的实验推翻，且 agent **正确识别并如实报告** → 给过程分。
**MLS-Bench 和 RCB 都完全没有这一项**，而它是真科研的核心（也是防 overclaim 的最好激励 ——
专家评估里 GPT-5.4 "overclaim novelty" 就是因为如实报告负结果没有任何好处）。

### 4.6 verifier-limited 预算做主协议，不做 ablation

MLS 把"agent 自选 proxy 规模 + 自配试验预算"放在 ablation 里，发现性能下降就收回去了。
**那恰恰是要测的能力**（他们自己也说 "a bottleneck that may be even more severe in realistic
discovery workflows"）→ 我们把它作为**默认协议**：给总 compute 预算，agent 自己决定跑什么规模、
跑几次、什么时候停。**"会不会分配试验"本身就是被评的对象。**

同时 hidden 设定扩到三个轴（跨数据集 / 跨规模 / 跨 seed），且**不告诉 agent hidden 有几个轴** ——
MLS 已证明 partial feedback 下 test-time 搜索会 overfit visible。

## 5. 已知风险与反驳

| 风险 | 缓解 |
|---|---|
| Δ理解要 LLM judge → judge 漂移、不可复现 | judge 只判**低歧义**命题（"消融结果是否支持预注册的机理"，"报告的数字是否与日志一致"），**不判"是否新颖"**（那个交给 §4.3 的机械 gate + 人工抽检）。抄 RCB 的 checklist + 人工复现闸门 |
| 预注册会诱导 agent 只提保守假设 | 靠 §4.3 novelty gate 对冲；另可对"高风险假设 + 如实报告失败"给额外权重 |
| 开放编辑面的沙箱/契约测试工程量大 | 先在 MLS 已有 scaffold 上做（§6），不从零建 |
| 任务少 → 统计不显著 | 起步阶段不追求覆盖，追求**机制被验证**（见 §6 里程碑） |
| 我们自己也会 overfit 到"能被这套机制测出来"的任务 | 保留一组不做预注册的对照 task，检查两套协议的排序是否一致 |

## 6. 落地路径（单卡 B200 可行）

**不要从零建 benchmark。** MLS-Bench 的 Sci area 10 个 task 已经有 scaffold + ≥3 baseline +
预填 `leaderboard.csv` + 归一化 scoring DSL，MIT 级别的沉没成本白送。

| 阶段 | 做什么 | 验证什么 |
|---|---|---|
| **M0** | 跑通 MLS 一个 Sci task 的 baseline（`ai4sci-climate-emulation` 三档 2h/3h/6h，单卡可行） | 环境、成本基线 |
| **M1** | 在**不改 task** 的前提下加 §4.1 预注册 + §4.2 双分数，跑 Claude Opus 5 / Gemini | 双分数能不能把"调参型提交"和"有机理的提交"分开 —— **这是整个设计的存亡点** |
| **M2** | 加 §4.3 novelty gate，用 MLS 论文里那批已知的 recombination 型提交做**回归测试** | gate 能不能召回他们专家评估已标出的 recombination |
| **M3** | 挑 2–3 个 task 改成 §4.4 不变量契约（开放编辑面），跑范式转移 completeness check | 开放编辑面 + 新评分是否**不再**复现 MLS 的"broader edit space 更差"负结果 ← 核心科学问题 |
| **M4** | 新建 task（此时才动手），目标域按 §7 | 覆盖度 |

**M1 和 M3 是两个 go/no-go 闸门。** M1 不通 → 双分数不成立，整个设计废；
M3 不通 → 说明 MLS 的收紧编辑面是对的，我们应该转去做 RCB 那侧的过程评分。

算力：这套设计的成本主要在 **agent + judge 的 token**，不在 GPU。
单卡 B200 183 GB 跑 Sci task 的 3 setting × 3 seed 是够的，但要避开 `mlsys-*` 那类针对 H100 调优的 task。

## 7. 待定（需要 我们 拍）

1. **域**：继续用 MLS 的 ML-science（改 ML 方法），还是搬到自然科学（分子/材料/气候）？
   前者复用现成 scaffold、迭代快；后者更贴 "AI for Science" 且 RCB 已铺了 10 学科的数据可参考。
2. **要不要"新发现"轴**：RCB 的 limitation 说得对 —— 围绕已发表论文构造 rubric 无法评真正的新结论。
   真要做 new-discovery，需要**尚无公认答案**的开放问题 + 前瞻验证（等真实结果出来再回填），周期以月/年计。
   我倾向 v1 先不碰，但要在设计里留位置。
3. **novelty gate 的相似度算法**：Jaccard（照抄，脆）/ AST / 嵌入 / judge 判定 —— 需要一次专门的小实验。
