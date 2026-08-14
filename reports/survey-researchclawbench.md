# ResearchClawBench

- **调研日期**：2026-08-13
- **一句话**：40 个从真实论文抽出来的**端到端自动科研**任务，给数据 + 相关文献，让 agent 自己做研究写报告，用专家 checklist + LLM judge 打分，**50 分 = 追平原论文，70+ = 超过**。
- **状态**：active（官网 leaderboard 实时更新，但 "No scored runs yet" —— 刚发布）
- 副标题：*Evaluating AI Agents for Automated Research from Re-Discovery to New-Discovery*
- arXiv 2606.07591；InternScience（上交，联系人 xu_wanghan@sjtu.edu.cn）
- Home <https://internscience.github.io/ResearchClawBench-Home/> · Code <https://github.com/InternScience/ResearchClawBench> · HF `InternScience/ResearchClawBench`（另有 ModelScope 镜像）

## 1. 它到底测什么

**Re-Discovery → New-Discovery**：给 agent 一个研究工作区（原始数据 + 相关工作 PDF + 专家写的任务指令），
不给原论文结论，让它自主完成研究并产出报告 + 代码 + 图，再和原论文比。

- **40 tasks = 10 学科 × 4**（实测 `ls tasks/` = 40，与声称一致 ✅）：
  Astronomy · Chemistry · Earth · Energy · Information · Life · Material · Math · Neuroscience · Physics
- 每个 task 目录（实测 `tasks/Earth_002/`）：
  ```
  task_info.json     任务描述 + 每个数据文件的 name/path/type/description（含来源引用）
  data/              真实科研数据：.nc / .gpkg / .csv / .h5 / .mat / .npy / .pt …
  target_study/      paper.pdf + images/ + checklist.json   ← 评分依据，agent 不可见
  related_work/      paper_000..N.pdf  相关工作
  ```
- 数据是真货，不是玩具：Earth_002 用 IPCC AR6 海平面上升速率（SSP2-4.5/3-7.0/5-8.5 三情景 .nc）+
  MIT 模型 1850–2014 热带气旋轨迹 + Global Mangrove Watch 全球红树林矢量，任务是"构建复合风险指数"。

## 2. 评测协议 ← 重点

两阶段：**Stage 1 自主研究**（agent 在 workspace 里跑）→ **Stage 2 参考式评测**（LLM judge 对 checklist 打分）。

- 每个 task 有专家手写的 `target_study/checklist.json`：**加权 criteria**（文本项 + 图像项），每项带技术关键词。
- judge 是 multimodal LLM peer reviewer（`evaluation/score.py`，RUBRIC 常量里写死了完整评分标准），
  **0–100 分，50 = 与原论文相当**，两种模式按 criterion 性质自动选：

| | Mode A 客观（指标/定量） | Mode B 主观（机理/论证） |
|---|---|---|
| 0 | 完全没提 | 完全没提 |
| 1–10 | 提了但无定量结果 | 只有空泛表述 |
| 21–30 | 方法有重大缺陷 | 证据不足 / 逻辑有洞 |
| **41–50** | **指标与原论文大致相当** | **深度与严谨度与原论文相当** |
| 51–70 | 明确优于论文 | 逻辑链更完整 |
| 71–90 | 方法与指标都大幅超越 | 提出论文未涉及的洞见 |
| 91–100 | 突破性 | 突破性原创贡献 |

- RUBRIC 里明确指示 judge **只评分、不许自己去解题**（防 judge 用自己的答案当标准），
  且"vague/generic 不给分"。这两条是它防 LLM-judge 常见失效模式的设计。
- **构建流程有人工复现闸门**：专家选论文 → 抽任务 → 设计 checklist → 收数据/相关工作 →
  **人类研究员从工作区独立复现一遍，验证每个 checklist 项都可达**。这是它敢用 50 分锚定论文的底气。
- 批量评测：`python3 -m evaluation.cli_eval eval_configs/*.yaml`，配置里定
  `agent_model` / `judge_model` / `tasks[].repeats` / `max_concurrent_runs`；
  ResearchHarness baseline 的预算是 `max_rounds: 500` / `max_runtime_seconds: 10800`（3h）/
  `max_input_tokens: 131072` / `compact_trigger_tokens: 96k`。

## 3. 代码实况

```
evaluation/       核心框架（2.2M，纯 Flask + vanilla JS，无重框架）
  server.py       Flask API + SSE 流式（可实时看 agent 写代码/画图）
  run_task.py     workspace 准备 + agent 子进程
  score.py        多模态 LLM 打分引擎（RUBRIC 在此）
  agents.json     agent 预设 —— 加自己的 agent 改这一个文件
  instructions_tmpl.py  所有 agent 共用的统一 prompt 模板
tasks/  (1.5G)    40 个 task，数据直接进 git（用 LFS）
eval_configs/     4 个批量评测样例 yaml
rcb-eval / rcb-clear   CLI 入口
```

- **agent-agnostic 是真的**：内置 Claude Code、Codex CLI、ARIS Codex、OpenClaw、Nanobot、
  EvoScientist、ResearchClaw，加自己的 agent 官方说"一行"（改 `agents.json`）。
  → 对我们意味着：**可以直接把 Claude Code / 自研 agent 挂上去跑，不用改 harness**。
- 依赖轻（Flask + vanilla JS），本地起 server 就能看 dashboard。
- **未跑通验证**（见 Gaps）。

## 4. 数据实况

HF `InternScience/ResearchClawBench`：**8847 文件 / 2.6 GB**（全量下也没压力，与 MLS 的 576 GB 天壤之别）

| 类型 | 文件数 | 体积 |
|---|---|---|
| .pdf（target + related work） | 287 | 1.34 GB |
| .nc | 70 | 0.36 GB |
| .csv | 393 | 0.19 GB |
| .npy / .npz | 2515 | 0.27 GB |
| .mat / .xlsx / .pt / .png / .txt | ~220 | 0.28 GB |

- 顶层还有 `download_tasks.py`、`build_viewer_manifest.py`、`eval.yaml`、`viewer/`、`evaluation/`
  → **HF 仓库 = repo 的超集镜像**；README 里 HF 下载标注为 "Additional / Optional"，
  说明 GitHub repo 已含 40 个 task 全量数据（实测 `tasks/` 1.5 GB 确实齐）。
- 许可证：仓库有 `LICENSE`（未细读，见 Gaps）。
- **污染风险明确存在**：target paper 都是已发表论文，前沿模型很可能训练时见过。
  它靠"不给原论文 + checklist 要求具体数值/机理"部分缓解，但**没有 held-out 设计**。这是它的结构性弱点。

## 4b. 分数实况 ← 最重要的单个事实

官网 leaderboard 是空的，但**论文 tex source 里有完整分数表**
（`paper/tex/tables/appendix_agent_scores.tsv` 7 个 agent × 40 task，
`appendix_llm_scores.tsv` 11 个 LLM × 40 task）。我自己聚合了一遍：

| Agent（40 task 均分） | | LLM（40 task 均分） | |
|---|---|---|---|
| **Claude Code** | **21.47** | **Claude-Opus-4.7** | **20.74** |
| Codex CLI | 18.42 | Claude-Opus-4.6 | 19.87 |
| OpenClaw | 16.64 | GLM-5.1 | 18.19 |
| ResearchClaw | 16.28 | Qwen3.6-Plus | 18.00 |
| EvoScientist | 15.47 | GPT-5.5 | 17.00 |
| ARIS Codex | 13.58 | GPT-5.4 | 15.28 |
| Nanobot | 12.81 | Gemini-3.1-Pro | 13.28 |

> 🔴 **703 次 run（280 agent + 423 LLM）中，达到 50 分的次数是 0。**
> 单次最高 48.0（agent）/ 49.0（LLM）；per-task frontier（每个 task 取全场最好）均值也只有 24.5 / 24.7。
>
> 即：**目前没有任何 agent 在任何一个 task 上追平过原论文。** "New-Discovery"（>70）完全没被触及。

- 分数分布极不均匀：`Astronomy_003` 全场都在 43–47.6（近乎饱和，可能偏易或 checklist 宽松），
  而 `Chemistry_002` 全场 0–5、`Earth_003` 全场 0–4（几乎无人得分 —— 要么太难，要么 task/数据有问题）。
  **这批极端 task 值得单独查，是 benchmark 设计缺陷还是真实难度，直接影响我们抄不抄它的 checklist 方案。**
- Claude Code 是最强 agent，Claude-Opus-4.7 是最强底座模型 —— 与我们手上的资源对齐，复现成本低。

## 5. 对我们的价值

**极高，而且和 MLS-Bench 正好互补 —— 两者拼起来几乎就是我们要做的事的全貌。**

| | MLS-Bench | ResearchClawBench |
|---|---|---|
| 任务形态 | 固定 codebase 内改一个组件 | 从数据 + 文献端到端做研究 |
| 科学域占比 | Sci 仅 10/140 | 10 个学科 100% |
| 评分 | 可执行指标 + DSL 规则 | 专家 checklist + LLM judge |
| 50 分含义 | 最强 baseline | 追平原论文 |
| 防作弊 | 锁编辑面 + hidden split | judge 禁自答 + 人工复现闸门 |
| 主要弱点 | 没有假设提出/实验设计 | 无 held-out，论文污染风险 |

可直接借的三点：
1. **checklist.json 这个 task 格式** —— 加权 criteria + 关键词 + 人工复现验证，是"主观科研产出"能打分的关键。这个模式我们可以直接 fork。
2. **`agents.json` 一行接入自研 agent + 统一 prompt 模板** —— harness 与 agent 解耦得很干净。
3. **两者共同的 50 分锚点语义** —— 两个团队独立收敛到"50 = 人类水平"，说明这是这类 benchmark 的事实标准，我们设计时应对齐而不是另发明一套。

B200 可行性：这个 benchmark 主要吃 **LLM API + CPU**（agent 在跑分析、画图、写报告），
GPU 需求来自个别 task（Material 有 `.pt` 预训练模型、Information 有深度学习分析）。
**单卡 B200 完全够**，真正的成本是 agent + judge 的 token 费。

## 6. Gaps & 疑问

- [ ] **没跑通**。下一步：起 `evaluation/server.py`，用 Claude Code 跑一个 task（建议 `Earth_000` 或
      `Physics_003`，官方样例 config 用的就是这两个），走完 Stage 1 + Stage 2。
- [ ] `checklist.json` 还没细读 —— 加权方案、item 数量、图像项怎么判，是我们要抄的核心，必须逐字看。
- [ ] LICENSE 没读；task 里的论文 PDF 二次分发的合规性要确认（我们如果 fork 要注意）。
- [x] ~~官网 leaderboard 空，无公开分数~~ → **已从 tex source 的 tsv 表拿到全部分数，见 §4b。SOTA 距 50 线还差一半。**
- [ ] `Chemistry_002` / `Earth_003` 全场接近 0 分 —— 查是 task 设计问题还是真难。
- [ ] `Astronomy_003` 全场 43–47.6 近饱和 —— 查 checklist 是否过宽。
- [ ] judge 用什么模型跑出的论文数字？judge 模型换了分数可比性如何？（`JUDGE_MODEL_NAME` 可配 → 存在
      judge 漂移问题，论文里有没有做 judge 一致性实验待查）
- [ ] `structai` 是它的依赖（`from structai import LLMAgent, multi_thread`）—— 未知库，要查是不是 InternScience 自家的。

## 本地文件

```
paper/paper.pdf (11M) + paper.txt + tex/
code/ResearchClawBench/   2.6G（含 40 task 全量数据）
data/ResearchClawBench/   HF 全量镜像（8847 文件 / 2.6G）
```
