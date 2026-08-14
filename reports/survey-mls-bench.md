# MLS-Bench

- **调研日期**：2026-08-13
- **一句话**：140 个"在固定研究脚手架里改一个算法组件"的可执行任务，考 AI 能否发明**可迁移**（跨 seed / dataset / scale）的 ML 方法 —— 不是刷单个 leaderboard。
- **状态**：active（2026.8 还在更新，已被 Qwen3.8-Max、Kimi K3 采用做官方评测）
- 全名：*MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI*
- arXiv 2605.08678（NeurIPS 2026 模板）；Berkeley / Princeton / 清华 / Purdue / UW / Harvard / UPenn / 上交 / UCSD / CMU

## 1. 它到底测什么

给 agent 一个**已有的强 baseline 代码库**，让它在**受限编辑面**内提出一个算法改动（新 loss / optimizer / 采样器 / 正则项 / 调度策略），然后在多个 setting 上跑，看增益是否迁移。

- 140 tasks × 12 areas（`metadata/areas_final.json`，各 area 数量相加 = 140，已核对）：

| area | n | area | n | area | n |
|---|---|---|---|---|---|
| LM 语言模型 | 18 | Opt 优化与理论 | 13 | DL 深度学习 | 11 |
| CAL 经典/自适应学习 | 14 | Rob 机器人 | 12 | **Sci AI for Science** | **10** |
| RL | 13 | V&G 视觉与生成 | 11 | Sys 系统/高效ML | 10 |
| TS 时序 | 10 | SCR 结构化与因果 | 10 | TL 可信学习 | 8 |

- **MLS-Bench-Lite** = 30 task 子集，覆盖全部 12 area，官方 leaderboard 就跑这个。
- **Sci area 的 10 个 task**（`areas_final.json['Sci']`）：
  `ai4bio-mutation-effect-prediction` / `ai4bio-protein-inverse-folding` / `ai4bio-protein-structure-repr` /
  `ai4sci-climate-emulation` / `ai4sci-inverse-diffusion-algo` / `ai4sci-mol-property-prediction` /
  `ai4sci-pla-binding-affinity` / `ai4sci-vs-contrastive-scoring` / `ai4sci-weather-forecast-aggregation` /
  **`pde-design-solver`**（命名不带 ai4 前缀，按目录名 grep `ai4*` 只会捞到 9 个 —— 踩过）

## 2. 评测协议 ← 重点

- 每个 task 一个 `score_spec.py`，用自家 DSL（`from mlsbench.scoring.dsl import *`）声明式定义：
  `term(name, col(...).lower()/.higher().bounded_power(bound=...))`。
- **归一化锚点是动态的**：*worst baseline = 0 分，best baseline = 50 分*
  （`tasks/ai4sci-climate-emulation/score_spec.py` docstring）。所以 **>50 = 超过该 task 最强人类 baseline**
  —— 和 ResearchClawBench 的 50 分语义撞上了，两个 benchmark 独立收敛到同一个设计。
- baseline 分数已预填在每个 task 的 `leaderboard.csv`（含 `seed` 列、多 baseline 多 seed，实测
  `ai4sci-climate-emulation` 有 cnn/ed/unet/hsr 四条 baseline @ seed 42），跑 agent 就能直接出归一化分。
- **隐藏测试**：`config.json` 的 `test_cmds` 里有 `"hidden": true` 的项
  （climate-emulation 的 `long-200ep` 就是隐藏的），agent 只看到 short/medium，长程泛化被藏起来评。
- **编辑面锁死**：`"allow_create": false`（不许新建文件）、`"rigorous_codebase": true`；
  baseline 以 `edits/*.edit.py` 的 patch 形式提供。这是它防"绕过任务改评测"的主要手段。
- **算力预算**：官方推荐 **agent 每 task 5 小时**（`[agent] timeout_sec = 18000`），leaderboard 全部按这个跑，
  改了就不可比。verifier 超时按 task 单独设（climate 三档 2h/3h/6h，各带 `compute: 0.33` 权重）。

## 3. 代码实况

```
src/mlsbench/     CLI + agent loop + 执行后端 + scoring（scheduler.py 自带单节点 GPU 队列）
src/openevolve/   vendored OpenEvolve —— 进化式搜索 agent（含 novelty_judge.py、database.py）
tasks/<task>/     140 个 task 定义：config.json / score_spec.py / parser.py /
                  task_description.md / scripts/*.sh / edits/*.edit.py / leaderboard.csv
harbor/ (451M)    预渲染的 Harbor 数据集，140 task，可用任意 Harbor agent 跑
vendor/           外部 package 注册表 + pre-edit patch
configs/          react.yaml / openevolve.yaml / discover.yaml
```

- 仓库 `tasks/` **实测 140 个目录**，与论文声称一致 ✅（`ls -d tasks/*/ | wc -l` = 140）。
- 10255 个 .py（绝大多数在 harbor/ 和 vendor/，核心 `src/mlsbench` 只有 1.3M）。
- runtime 三选一：`container_runtime: docker | apptainer | local`（conda 兜底）；
  scheduler 二选一：SLURM 或自带单节点 GPU 队列（`--gpus 0,1,2,3`）。
- 三条主要入口：`mlsbench fetch/build` → `mlsbench agent <task> --model <m>` → `mlsbench score task <task>`。
- **未跑通验证**（还没实际执行，见 Gaps）。

## 4. 数据实况

HF `Bohan22/MLS-Bench-Tasks` 共 **2201 文件 / 575.9 GB**，但构成极度偏斜：

| 类型 | 文件数 | 体积 |
|---|---|---|
| **`.sif`（Apptainer 镜像）** | 67 | **575.93 GB** |
| .py / .sh / .json / .md / .jsonl / .yaml | ~2110 | **~20 MB** |

单个最大：`sif/Neural-Solver-Library.sif` **112 GB**、`LLaDA.sif` 34 GB、`ClimaX.sif` 26 GB。

- **`--exclude "*.sif"` 后只有 24 MB**，task 定义全在里面。我们只拉了这部分（教训：无脑 `hf download` 会拖 576 GB，实测拖到 249 GB 才掐掉）。
- HF 的 `tasks/` 只有 **49 个目录**，而 repo 里是 140 个 —— HF 侧只补充需要额外数据/镜像的那批，**task 定义的权威来源是 GitHub repo**。
- 镜像另有 Docker Hub 副本（`bohanlyu2022/mlsbench-harbor-*`），要跑时按 task 单拉，别整包下。

## 4b. 分数实况（`paper/tex/tabs/maintab.tex`，12 area 算术平均）

| | LM | Rob | V&G | RL | Sys | **Sci** | Opt | CAL | DL | TS | SCR | TL | **Avg** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Human SOTA** | 43.7 | 41.7 | 41.3 | 35.2 | 45.6 | **43.3** | 41.3 | 41.3 | 41.3 | 42.8 | 47.6 | 45.6 | **42.6** |
| *Vanilla* Claude Opus 4.6 | 26.9 | 38.4 | 12.7 | 21.8 | 33.9 | 26.2 | 31.3 | 30.1 | 36.6 | 26.5 | 26.6 | 26.7 | 28.1 |
| *Vanilla* Gemini 3.1 Pro | 39.0 | 23.2 | 21.6 | 10.9 | 29.7 | 33.4 | 42.7 | 18.6 | 40.4 | 16.2 | 12.4 | 30.1 | 26.5 |
| **Agent** Claude Opus 4.6 | 35.0 | 45.6 | 31.2 | 28.2 | 41.9 | 28.2 | **50.1** | 36.6 | 38.5 | 29.8 | 39.9 | 27.6 | **36.0** |
| **Agent** Gemini 3.1 Pro | 43.8 | 31.9 | 34.4 | 26.9 | 38.0 | **34.4** | 42.9 | 27.1 | 44.8 | 34.7 | 25.8 | 33.5 | 34.9 |
| **Agent** GPT-5.4 | 34.7 | 21.1 | 21.4 | 12.4 | 22.5 | 23.1 | 45.4 | 34.6 | 31.6 | 19.5 | 28.4 | 39.4 | 27.8 |

- 最好成绩 **36.0（Agent Claude Opus 4.6）vs Human SOTA 42.6** —— 整体仍低于人类，但差距只有 ~6.6 分。
- **agent 脚手架带来 +8～10 分**（Vanilla 28.1 → Agent 36.0），比换模型的影响大。
- **Opt area 已被超越**：Agent Claude Opus 4.6 拿 50.1 > Human 41.3。说明纯优化算法设计上 AI 已到人类线以上。
- **Sci area 是最落后的领域之一**：Human 43.3，最好 agent 只有 34.4（Gemini）/ 28.2（Claude）。
  → 与 ResearchClawBench 的结论一致（那边 0/703 达 50）。**"AI 做科学"目前明确没到人类水平，这是我们的机会窗口。**

## 5. 对我们的价值

**高。这是目前和我们要做的事最接近的参照系。**

可直接借的四点：
1. **动态 baseline 锚点归一化**（worst=0 / best=50）—— 解决跨 task 分数不可比，比固定阈值好。
2. **`hidden: true` 隐藏 split** —— 低成本防过拟合评测集。
3. **受限编辑面 + `allow_create: false`** —— 把"agent 改评测脚本作弊"这条路堵死，且让改动可 diff、可归因。
4. **声明式 scoring DSL** —— 加新 task 只写 `score_spec.py`，不碰 harness。这个抽象值得抄。

单卡 B200 可行性：自带单节点 scheduler + `container_runtime: apptainer` 就能跑，`compute_scale` 选项专门为
H200 级大卡加过（PR #9）。但 `mlsys-fused-attention` 明确针对 H100 调优，B200 上 baseline 数会漂 → 这类
Sys task 不可直接对比 leaderboard。**Sci area 的 10 个 task 单卡跑最现实**，也是我们的目标域。

不适配的地方：它的 Sci 只占 10/140，且全是"给定 codebase 改一个组件"的形态 —— **没有假设提出、实验设计、
文献综合**。我们如果要做 AI4Science，这块空白正是差异点（RCB 补的就是这一块）。

## 6. Gaps & 疑问

- [ ] **没实际跑通**。至少要跑一个 Sci task 的 baseline 验证环境（README 自己也建议先跑 baseline）。
- [x] ~~论文 leaderboard 分数~~ → 已从 `tex/tabs/maintab.tex` 抄入 §4b。
- [ ] 附录还没读：`e_prompts_and_tools.tex`（agent prompt 与工具集）、`d_human_expert_assessment.tex`
      （Human SOTA 42.6 怎么测出来的 —— 这个方法论对我们定 baseline 很关键）、`exp_hack_ablation.pdf`
      / `exp_hidden_bias.pdf`（作弊与隐藏 split 偏差的消融，正是我们要抄的防作弊证据）。
- [ ] `metadata/mls_bench_lite.json` 里装的是 **15 个 leaderboard 模型定义**，不是 30 个 task 列表 ——
      文件名有误导；Lite 的 task 清单在 repo README 的折叠表里。
- [ ] 论文说 12 domains 含 "AI for Science"，但 `pde-design-solver` 归 Sci、`ai4sci-inverse-diffusion-algo`
      更像方法学 —— area 划分标准需要读论文 §确认。
- [ ] 2026.5 改过聚合方式（几何平均 → 算术平均），旧引用的数字要注意版本。

## 本地文件

```
paper/paper.pdf (5.2M) + paper.txt + tex/（sections/ 齐全）
code/MLS-Bench/         503M，git clone --depth 1
data/MLS-Bench-Tasks/   24M（已排除 .sif）
```
