# M0 实验记录 — 五个任务逐个

> 2026-08-13/14 在 `gpu-box` 实跑。本文件是**实验记录**（每个任务跑了什么、得到什么数、与官方差多少）；
> 环境搭建与踩坑见 `m0-runbook.md`，改造设计见 `open-ended-conversions.md`。
> 原始产物：`m0-evidence/*.leaderboard.csv`（我们跑出的行 + 官方行同文件）、`m0-evidence/logs/*.log`。

## 0. 共用环境

| 项 | 值 |
|---|---|
| 机器 | pod `<POD>`，容器 `gpu-box`，**无任何容器运行时** |
| 后端 | `container_runtime: local` + Miniforge3（每个 package 一个 `mlsbench-<pkg>` conda env） |
| GPU | 1× B200 183 GB，driver 580.126.09，CUDA 13.0，sm_100 |
| mlsbench | `pip install -e ".[agent]"` + 手动补 `packaging` + 我们的 3 个 patch |
| 配置 | `configs/local.yaml`（`data_root: $SCRATCH2/data`），**每条命令都要显式 `--config`** |
| driver | `scripts/run_baselines.sh <task> <seed>` —— 每次只跑一个 `--name`、串行（绕开并发 race） |
| seed | **只跑了 seed 42**（官方多数锚点是多 seed 均值 —— 这是下面差异的主因之一） |

## 1. `ml-clustering-algorithm`（CAL）

```bash
scripts/run_baselines.sh ml-clustering-algorithm 42
# 等价于：mlsbench baseline ml-clustering-algorithm --name {kmeans,dbscan,hdbscan} --seed 42 --config configs/local.yaml
```

- **规模**：3 baseline（kmeans / dbscan / hdbscan）× 3 setting（blobs / moons / **digits=hidden**）= 9 指标
  （每 setting 三个：ARI / NMI / silhouette）
- **墙钟**：**6.6 s / baseline**（3 个 setting 合计），全任务 ~20 s。CPU only。
- **复现度**：**kmeans 9/9 逐位一致** ✅

| 指标 | 我们 | 官方 | 位置 |
|---|---|---|---|
| ari_blobs | 0.9353907809331388 | 0.935391 | = **best 锚点** |
| nmi_blobs | 0.9361059737003373 | 0.936106 | = best 锚点 |
| silhouette_blobs | 0.66717689405253 | 0.667177 | = **worst 锚点** |
| ari_moons | 0.4811166491867085 | 0.481117 | = worst 锚点 |
| ari_digits | 0.5344065110201505 | 0.534407 | = best 锚点 |

- **同时验证了完整打分链路**：追加一条 `selfcheck:kmeans-replica`（`is_final=true`、非 `baseline:` 前缀）后
  `mlsbench score` 输出 `Task Score (gmean) 0.303`（blobs 0.333 / moons 0.167 / digits 0.500）——
  由此反解出评分语义（见 runbook）。
- **日志**：`logs/m0_base_clust.log`（含 race 崩溃现场）、`logs/m0_clust_p.log`（patch 后成功）

## 2. `llm-scaling-law-discovery`（LM）

```bash
scripts/run_baselines.sh llm-scaling-law-discovery 42
```

- **规模**：4 baseline（human_exact / sldagent_style / kernel_ridge / xgboost）× 3 setting
  （sld-vocab / **sld-lrbsz=hidden** / sld-dataconstrained）× 4 指标（r2/mae/rmse/nmae）= 12 指标
- **墙钟**：7.3 – 25.9 s / baseline，全任务 **66 s**。CPU only。
- **复现度**：分化明显

| baseline | 12 指标里逐位一致 | 说明 |
|---|---|---|
| `kernel_ridge` | **12/12** ✅ | 确定性闭式解 |
| `human_exact` | 9/12（另 3 个 <1e-3） | 论文闭式解 + `scipy.least_squares` 拟合，优化器版本漂移 |
| `sldagent_style` | 8/12（另 4 个 <1e-3） | 同上 |
| `xgboost` | **0/12** | 差到 1e-2 量级，例：`r2_sld_lrbsz` 我们 −1.4949 vs 官方 −1.4046 |

- **实质发现**：**hidden setting `sld-lrbsz` 上全部 4 个 baseline 的 R² 都是负的**
  （锚点 worst −413.70 / best −0.0498）。连照抄论文闭式解的 `human_exact` 都不外推。
  → 这个 setting 是现成的科学难题，不用我们造。
- **日志**：`logs/m0_slaw2.log`

## 3. `optimization-nas`（Opt）

```bash
scripts/run_baselines.sh optimization-nas 42
```

- **规模**：3 baseline（random_search / rea / bananas）× 3 setting（CIFAR-10 / CIFAR-100 / ImageNet16-120）
- **墙钟**：4.1 / 4.2 / 15.9 s，全任务 **24 s**。**不用 GPU**（`compute: 0.01`、`use_cuda: false`，纯 numpy 查 NB201 表）
- **复现度**：**0/9 逐位一致**，但差异方向随机、量级 ≤0.9pp

| baseline | CIFAR-10 | CIFAR-100 | ImageNet16-120 |
|---|---|---|---|
| random_search | 93.13 / 官方 93.38 | 70.10 / 70.65 | 44.70 / 44.57 |
| rea | 93.35 / 93.38 | 71.26 / 70.43 | 44.83 / 45.25 |
| bananas | 92.90 / 93.47 | 71.08 / 70.43 | 45.90 / 45.23 |

→ 原因明确：这三个 baseline 都是**随机搜索**，且官方锚点是**多 seed 均值**，我们只跑 seed 42。
- **日志**：`logs/m0_nas.log`

## 4. `ml-symbolic-regression`（CAL）

```bash
scripts/run_baselines.sh ml-symbolic-regression 42
```

- **规模**：3 baseline（standard_gp / parsimony_gp / lexicase_gp）× 3 benchmark
  （nguyen7 / nguyen10 / **koza3=hidden**），指标 = `test_r2`
- **墙钟**：20.2 / 13.4 / **264.3** s，全任务 **298 s**。CPU only。
- **复现度**：**完全不可比**，而且差异是数量级的

| baseline | nguyen7 | nguyen10 | koza3 |
|---|---|---|---|
| standard_gp | **0.9977 / 官方 0.3297** | 0.8836 / 0.5875 | 0.9855 / 0.9925 |
| parsimony_gp | 0.9984 / 0.9855 | 0.6601 / **0.8091** | 0.9982 / 0.9956 |
| lexicase_gp | 0.9856 / 0.9681 | **1.0000 / 0.7144** | 0.99998 / 0.9224 |

→ 遗传编程本身随机，加上 gplearn / numpy 版本差异。**我们的复现多数比官方"更好"**
（standard_gp 在 nguyen7 上 0.33 → 1.00），说明**这个任务的官方锚点在我们环境里完全不能用**。
- **日志**：`logs/m0_symreg.log`

## 5. `cv-classification-loss`（DL）—— 唯一吃 GPU 的

```bash
# 全量不可行，只做 1-epoch 通路验证：
mlsbench build pytorch-vision --config configs/local.yaml     # 需 Tier-2 torch override
python custom_loss.py --arch resnet56 --dataset cifar100 --epochs 1 --batch-size 128 ...
```

- **规模（声明）**：3 baseline × 3 setting（ResNet-56/CIFAR-100、VGG-16-BN/CIFAR-100、MobileNetV2/FashionMNIST）
  × **200 epoch**，指标 = 200 epoch 中 test 集上的最好准确率
- **实跑**：**只跑了 1 epoch**（`label_smoothing` / resnet56-cifar100 / seed 42）

  ```
  [env] torch 2.9.1+cu130  cudnn.enabled(after sitecustomize) = False
  TRAIN_METRICS: epoch=1 train_loss=4.5710 train_acc=2.23 test_loss=4.2700 test_acc=4.28
  TEST_METRICS: test_acc=4.28
  [wall] 162s for 1 epoch
  ```

  两次独立运行**逐位相同** → 关掉 cuDNN 后是确定性的。
- **为什么只跑 1 epoch**：cuDNN 在 B200 上 SIGSEGV，只能整体关闭（runbook 第 13 条），
  代价 **162 s/epoch** → 200 epoch ≈ **9.0 h/setting**，全量 3×3 ≈ **81 h**。本机不划算。
- **与官方对比**：**无法对比** —— 官方只报 200-epoch 的最好准确率，没有逐 epoch 中间值。
- **日志**：`logs/m0_cvloss4.log`（segfault 现场）、`logs/m0_cvloss_1epoch.log`（成功）、`logs/m0_gpu.log.gz`（build）

## 6. 汇总：复现度分层，以及一个必须接受的结论

| 任务 | 逐位一致 | 墙钟 | 结论 |
|---|---|---|---|
| ml-clustering-algorithm | **9/9** ✅ | 20 s | 确定性，官方锚点可直接用 |
| llm-scaling-law-discovery | kernel_ridge **12/12** ✅；其余 0–9/12 | 66 s | 确定性 baseline 可用；拟合类有 <1e-3 漂移；xgboost 到 1e-2 |
| optimization-nas | 0/9（差 ≤0.9pp） | 24 s | 随机搜索 + 官方是多 seed 均值 → 需自己多 seed |
| ml-symbolic-regression | 0/9（**数量级差异**） | 298 s | 官方锚点**在我们环境里不可用** |
| cv-classification-loss | 未跑全量 | 162 s/epoch | 通路通、成本不划算 |

> ⚠️ **更正我之前的说法**：我在汇报里概括成"逐位精确复现官方数值"，那只对
> `ml-clustering-algorithm` 全部指标和 `llm-scaling-law-discovery` 的 `kernel_ridge` 成立。
> **随机/演化类 baseline（nas、symbolic-regression）完全不可比。**

**对项目的直接后果**：MLS-Bench 的 0/50 锚点是从 `leaderboard.csv` 的 worst/best baseline 算的，
所以**只要 baseline 不可复现，锚点就不可继承**。我们必须：

1. 对随机类任务**自己跑多 seed**（官方用 seeds `[42,123,456]`，`configs/local.yaml` 里就有）重建锚点；
2. 在自己的 benchmark 设计里，**把"锚点由哪个环境、哪些 seed 产生"记进 task 元数据** ——
   MLS-Bench 没记，这就是它今天不可复现的根因；
3. 优先用**确定性 baseline** 做机制验证（M1 选 `ml-clustering-algorithm` 是对的：9/9 逐位一致，
   6.6 s/次，是唯一可以当回归基线的任务）。

## 7. 尚未做的

- [ ] 多 seed 重跑（seeds 123 / 456）建自洽锚点 —— 上面第 1 条
- [ ] `cv-classification-loss` 全量（需先解决 B200 cuDNN，或换有容器运行时的机器用官方镜像）
- [ ] 跑 **agent**（M0 只跑 baseline；agent 需要接 LLM provider，接法见 runbook）
