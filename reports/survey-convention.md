# 调研规范（文献 / 项目）

> 默认规则。除非另行说明，所有调研按此执行，不必再次确认。

## 核心原则

**代码、数据集、benchmark 本体比论文重要。** 论文只是入口，必须把可运行的东西拉到本地。
只读了 abstract / 只看了官网 = **没做调研**。

## 一个项目一个文件夹

```
docs/survey/<slug>/
├── NOTES.md      唯一手写文件（模板见下）
├── meta.yaml     结构化元数据（链接、日期、规模、指标）
├── paper/        paper.pdf + tex/（arXiv e-print 解包）+ paper.txt
├── site/         官网 / leaderboard 快照（.md，含抓取日期）
├── code   →      symlink $SCRATCH/survey/<slug>/code
└── data   →      symlink $SCRATCH/survey/<slug>/data
```

`<slug>` = 小写连字符，如 `mls-bench`、`researchclawbench`。

**存储分层**：`NOTES.md` / `meta.yaml` / `paper/` / `site/` 在 SenseiFS 并进 git（小、precious）；
`code/` `data/` 在 localssd 且 gitignore（大、可重下）。

## 必须抓的四样

| # | 内容 | 怎么拿 |
|---|---|---|
| 1 | **PDF** | `arxiv.org/pdf/<id>` |
| 2 | **tex source** | `arxiv.org/e-print/<id>` 解包 → `paper/tex/`（附录、prompt、完整 task 表通常只在 tex 里） |
| 3 | **代码** | `git clone --depth 1` 到 `code/`；有 submodule 要拉 |
| 4 | **数据集** | `hf download --repo-type dataset` 到 `data/`；HF 没有就找 ModelScope / GitHub release / 官网 |

任何一样拿不到 → 在 `NOTES.md` 的 Gaps 里写明**为什么**（403 / 未发布 / 需申请），不要静默跳过。

一键执行：`scripts/survey-fetch.sh <slug> <arxiv-id> <github-url> [hf-dataset]`

## NOTES.md 模板

```markdown
# <Name>
调研日期 / 一句话定位 / 状态（active·stale·abandoned）

## 1. 它到底测什么
任务形态、输入输出、领域覆盖、规模（几个 task / 几条数据）

## 2. 评测协议  ← 最重要
指标定义、打分谁来打（rule / LLM-judge / 人工）、pass 判据、防作弊设计、
跑一次的成本（GPU 时 / API 费）

## 3. 代码实况  ← 读了代码才能写
仓库结构、入口脚本、能不能跑起来（试过就写结论）、依赖重不重、
真实 task 数 vs 论文声称、硬编码/泄漏问题

## 4. 数据实况
实际字段、样本条数、许可证、是否含 held-out、有无污染风险

## 5. 对我们的价值
可复用什么（harness / task 格式 / 评分器）、不可用的原因、
单卡 B200 能否跑、是否值得 fork

## 6. Gaps & 疑问
拿不到的东西 + 原因；需要读原文/问作者的点
```

## 规矩

- **读代码 > 读论文**。第 3、4 节必须来自实际文件，不能来自论文描述。论文声称与代码不一致时**记下差异** —— 这本身就是发现。
- 数字必须**标注出处**（`paper §4.2` / `code: eval/run.py:88`）。不确定就写"未验证"。
- 下载大数据集前先看体积；> 20 GB 先只拉 metadata + 一个 shard，在 NOTES 里说明。
- 所有下载进 tmux（本机 tmux 3.2a 已装）。
- 每个项目调研完 commit 一次，message：`survey: <slug> — <一句话结论>`。
