# M0 Runbook — 在 gpu-box 上跑通 MLS-Bench baseline

> 2026-08-13 实测。**所有结论均来自实际执行**，不是读 README 推断。
> 目标：只跑 baseline（不跑 agent），验证环境 + 拿到可复算的分数。

## 战果

| 任务 | area | 包 | 状态 |
|---|---|---|---|
| `ml-clustering-algorithm` | CAL | scikit-learn (CPU) | ✅ 3 baseline × 3 setting 全跑通；**kmeans 9/9 逐位复现**；完整打分链路验证 |
| `llm-scaling-law-discovery` | LM | scaling-law-lab (CPU) | ✅ **4 baseline 全跑通，锚点算出** |
| `optimization-nas` | Opt | naslib (**CPU**，`use_cuda:false`) | ✅ **3 baseline 全跑通，锚点算出**（秒级） |
| `ml-symbolic-regression` | CAL | gplearn (CPU) | ✅ **3 baseline 全跑通，锚点算出**（~5 min） |
| `cv-classification-loss` | DL | pytorch-vision (**GPU**) | ⚠️ **管线已打通但算力上不划算**：1 epoch 出 `TEST_METRICS`，但要关掉 cuDNN 才不崩 → 2m26s/epoch → 200 epoch ≈ **8.1 h/setting**（全量 3 baseline × 3 setting ≈ 73 h）。详见下面第 13 条 |

**M0 = 4/4 跑通**，四个任务覆盖四类不同的"科学动作"：
无监督算法设计 / 标度律假设拟合 / 搜索与预算分配 / **符号方程发现**。全部 CPU，最长 ~5 分钟。

> ⚠️ 诚实说明两点：(1) area 上是 **3 个**不是 4 个（CAL×2 + LM + Opt）—— `ml-clustering-algorithm`
> 与 `ml-symbolic-regression` 同属 CAL，但"科学动作"确实不同（改算法结构 vs 在符号空间搜索方程）。
> 补上还在下载的 `cv-classification-loss`(DL) 才是 4 个 area。
> (2) 第 4 个任务原定 `cv-classification-loss`，换成 `ml-symbolic-regression`：前者要 340 MB CIFAR
> 且 3 baseline × 3 setting × 200 epoch 是小时级，后者 5 分钟且是**方程发现**（AI4Science 原型），
> 轴也更不重复。cv-loss 仍在后台下载，留作 M4。

> 注：`optimization-nas` 的官方锚点是多 seed 均值（CIFAR-10 worst 93.38 / best 93.47），
> 我们只跑了 seed 42（93.13 / 93.35 / 92.90），差异 ~0.25pp，属正常 seed 方差。

## 环境事实（实测）

| 项 | 状态 |
|---|---|
| 容器运行时 | ❌ **docker / podman / apptainer / singularity 全无** → 只能走 `local` 后端 |
| conda | ❌ 原本没有 → 装 Miniforge3 到 `$SCRATCH/miniforge3` |
| GPU | ✅ 单卡 B200 183 GB，driver 580.126.09，CUDA 13.0，**sm_100 / capability (10,0)** |
| torch | ✅ `2.9.1+cu130` 实测可用（`torchvision 0.24.1+cu130`），4096² matmul 通过 |
| 网络 | ✅ pypi / github / huggingface / arxiv 通；HF 无 token 会 **429** |

## 八个实测踩到的坑（按严重度）

### 🔴 1. torch 2.5.1 已经装不上了 —— 影响 35/66 个包

`pip install torch==2.5.1 --index-url .../cu121` 失败：

```
ERROR: Could not find a version that satisfies the requirement
       nvidia-cudnn-cu12==9.1.0.70   (from versions: ..., 9.0.0.312, 9.1.1.17, ...)
```

**⚠️ 更正（我先前的判断错了一半）**：这个 wheel **并没有从 PyPI 撤下** —— 我核实过
`pypi.org/pypi/nvidia-cudnn-cu12/9.1.0.70/json` 返回 `yanked=False`，文件在。
真正的原因是它**不在 pytorch 的 cu121/cu124 wheel 索引里**（该索引 9.x 的列表从
`9.0.0.312` 直接跳到 `9.1.1.17`，实测 grep 计数为 0），而命令用的是 **`--index-url`（排他）**，
所以 pip 根本回落不到 PyPI。

统计 `vendor/pkg_configs/*/` 的 `base_image`：

| torch pin | 包数 |
|---|---|
| **2.5.1** | **35** |
| 2.4.1 | 9 |
| 2.6.0 | 6 |
| 其他 / 无 torch | 16 |

→ **MLS-Bench 的 local/conda 后端今天对 35/66 个包完全不可用**。Docker/Apptainer 路径不受影响
（用的是预构建镜像）—— 这解释了他们为什么要在 HF 上放 576 GB 的 `.sif`。
**没有容器运行时的机器（比如我们）只能覆盖不到一半的包。**

**我们的解法（两档，第一档保数值可比）**：

- **Tier 1（默认开启，零数值变化）**：给任何指向 `download.pytorch.org` 的 pip 命令自动追加
  `--extra-index-url https://pypi.org/simple`。实测 `torch 2.5.1+cu121 + torchvision 0.20.1` 立刻装上，
  **torch 版本不变 → baseline 数值仍与官方 leaderboard 可比**。35/66 个包因此复活。
- **Tier 2（按需 opt-in）**：只有当包**真要在 B200 上跑 CUDA kernel** 时才升版本
  （torch 2.5.1 的 `arch_list` 到 sm_90 为止，B200 是 sm_100，实测 matmul 直接
  `PTX JIT compiler library not found`）：
  ```bash
  export MLSBENCH_TORCH_VERSION=2.9.1 MLSBENCH_TORCHVISION_VERSION=0.24.1 MLSBENCH_TORCH_CUDA=cu130
  ```
  ⚠️ Tier 2 **会改数值**，用了就必须自己重跑全部 baseline 建自洽锚点。

**另一个反直觉的点**：`ensure_conda_env()` 调 `_conda_base_install_cmds()` 是**无条件的，不看
`use_cuda`** —— 所以像 naslib 这种 `use_cuda:false` 的纯 CPU 包，只因为 `base_image` 是 pytorch 镜像，
照样要过 torch 安装这一步，照样需要 Tier 1。

### 🔴 2. `holdout/` 目录不在 repo 里 —— 15 个 task 的 parser 直接 import 失败

`tasks/ml-clustering-algorithm/parser.py:37` `import dgp`，期望路径 `<repo>/holdout/<task>/dgp.py`。
公开 clone **没有 `holdout/`**。15 个 task 的 parser 依赖它（clustering / 4 个 causal / anomaly /
ensemble / symbolic-regression / missing-data / 4 个 optimization / scaling-law）。

真值文件其实**在 repo 里**，只是在两个不同的 harbor 路径：

```
harbor/tasks/mls-bench__<task>/tests/eval/_inputgen/holdout/<task>/   # 规范位置，14 个 task
harbor/tasks/mls-bench__<task>/tests/meta/                            # 另 1 个 + 额外数据文件
```

除 `dgp.py` 外还有别的 held-out 数据，例如
`llm-scaling-law-discovery` 的 `sld_{vocab,lrbsz,dataconstrained}_test.jsonl`、
`optimization-nas` 的 `nb201_tables.json.gz`。**只搬 dgp.py 会在打分那一步才炸**
（`Could not score predictions: No such file`，而且**退出码仍是 0**）。

> 🔎 **顺带一个泄漏面**：held-out 真值虽然不进 agent 容器，但**确实在公开 repo 里**（harbor 子树下）。
> 任何能读仓库文件系统的 agent 都能拿到 hidden 设定的答案。我们自己的设计要堵这个。

### 🟠 3. 同 group 内 test_cmds 并发 → `.local_scripts` 互相覆盖（race）

`src/mlsbench/agent/tools.py` 的 "mirror sibling files" 会把**兄弟测试脚本原封不动**拷进
`.local_scripts/`，覆盖掉另一个并发命令**已经做过路径翻译**的同名文件。结果：被覆盖的那个脚本
里的 `cd /workspace` 没被翻译 → `cd: /workspace: No such file` → exit 2。

实测：`ml-clustering-algorithm` 的 blobs/moons/digits 同属 group 1，**blobs 每次都输**，
单独 `--label blobs` 跑就成功。已打 patch（把 `.sh` 兄弟文件也做翻译再写入）。

### 🟠 4. `extra_files` 在 local 模式被忽略

`pkg_config.extra_files` 在 Docker/Apptainer 里会 COPY 进镜像，local 模式的 `path_map` 里没有
对应项 → `python /opt/mlsbench-extra/prepare_data.py` 报 exit 2。影响 4 个包
（CleanDiffuser / humanoid-gym / scaling-law-lab / robomimic）。已打 patch（`dst → 解析后的 src`）。

### 🟡 5. `local` 后端**并非**硬依赖 conda —— 但它的无 conda 路径在本机不可用

**⚠️ 更正**：我先前说"硬依赖 conda"不准确。代码里**有**无 conda 的降级路径 ——
`_has_conda_support()` 为假时，`build` 会把依赖 `PIP_TARGET` 装进
`vendor/local_site_packages/<pkg>` 并在运行时注入 `PYTHONPATH`；`wrap_with_conda()`
在没 conda 时也会原样返回不包裹。`ensure_conda_env()` 的 raise 只在
"配置了 conda_env/conda_prefix 或 PATH 上探测到 conda" 时才可能触发。

**但这条降级路径在本容器里跑不通**：任务脚本和 `local_install_cmds` 调的是裸 `python` / `pip`，
而本机只有 `/usr/bin/python3`，**没有 `python`**；不包裹时 PATH 原样继承 → `python: command not found`。
（`_prefer_env_python_for_pip()` 只在 `use_conda=True` 时才把 `pip` 改写成 `python -m pip`。）

→ 所以装 Miniforge3 仍是最省事的解法；另一条路是提供一个 `python` shim。

### 🟡 6. `packaging` 没在 pyproject 声明

`pip install -e ".[agent]"` 后 `mlsbench --help` 立刻 `ModuleNotFoundError: No module named 'packaging'`（`cli.py:41`）。

### 🟡 7. 默认 config 路径指向不存在的文件

所有子命令默认 `--config configs/config.yaml`，但 repo 里只有 `react.yaml`/`openevolve.yaml`/`discover.yaml`。

### 🟡 8. `--label` 分开跑会把指标拆到不同行且永远 `is_final=false`

`score` 只认 **`is_final=true` 且非 `baseline:*`** 的行。按 label 分次跑 → 每行只有部分指标、
`is_final=false` → `score` 报 "No results"。必须**一次跑完一个 baseline 的所有 label**
（这也是坑 3 必须修的原因）。

### 🟠 9. leaderboard 的 WAL 会把"已删掉的行"静默复活

`Leaderboard.add()` 是 append-WAL → replay-WAL → 全量重写 CSV。所以**只要你 out-of-band 还原或手改了
`leaderboard.csv` 而没同时清 WAL**，下一次 `add()` 就会把 WAL 里的旧行**静默插回来**（包括失败运行留下的
全空行）。我们的日志里那句反复出现的
`[leaderboard] WAL replay: recovered N rows lost by external file replacement` 就是它在生效。

→ **规程：还原 leaderboard 必须与清 WAL 同一步完成**：
```bash
rm -f /tmp/mlsbench-leaderboard-locks-$(id -u)/<task>-leaderboard-*.wal   # 该任务无运行在飞时
```
（读路径是干净的：`all_records()` 只用 `LOCK_SH` 且不 replay，所以 `score` 本身不会改写 CSV。）

### 🟡 10. README 给的打分命令是错的

README:191 写 `mlsbench score task <task>` → argparse 直接报
`unrecognized arguments`。真实形式是 `mlsbench score <task>`（`task` 是 `score` 的单个位置参数）。

### 🟡 11. `mlsbench baseline <task>` 不给 `--name` 会并发扇出

不带 `--name` 时会用 `ThreadPoolExecutor(max_workers=len(baselines))` **同时**跑所有 baseline，
而每个 baseline 内部还并发跑它 group 里的所有 label —— 单卡机器上轻易十几个进程互抢
（且直接命中坑 3 的 race）。**我们的 driver 每次只传一个 `--name`、串行跑**，就是为这个。

### 🟡 12. 环境漂移会让某些 baseline 直接 import 失败

例：`trimap` / `pacmap` 在模块顶层 `import pkg_resources`，而新解析出的 `setuptools 84` 已经移除了
`pkg_resources` → 这两个 baseline 在 `ml-dimensionality-reduction` 上直接不可用
（修复：`pip install "setuptools<81"`）。我们选的 4 个任务不受影响，但扩任务时要预期这类腐烂。

### 🔴 13. torch 2.9.1+cu130 的 cuDNN 在 B200(sm_100) 上做 resnet56 的 conv 会 SIGSEGV

`cv-classification-loss` 的 baseline 直接 exit=139。用 `PYTHONFAULTHANDLER` 拿到 C 级回溯，
崩点精确在 **`torch/nn/modules/conv.py:543 _conv_forward`**，第一个训练 batch 内。

逐个排除（每条都实跑）：

| 假设 | 结果 |
|---|---|
| 数据路径不对 | ❌ 是另一个问题（见下），修好后仍崩 |
| DataLoader worker fork（`num_workers=4`） | ❌ `num_workers=0` + `pin_memory=False` 仍崩 |
| fork-after-CUDA / OpenMP 线程数 | ❌ `OMP_NUM_THREADS=1` 和 `16` 都能单独跑通 dataloader |
| `/dev/shm` 只有 63 MB | ❌ 不是（`remount` 虽被拒，但 `num_workers=4` 单独测能过） |
| `cudnn.benchmark=False` | ❌ 仍崩 |
| `cudnn.allow_tf32=False` | ❌ 仍崩 |
| `cudnn.deterministic=True` | ❌ 仍崩 |
| **`cudnn.enabled=False`** | ✅ **resnet56 fwd+bwd 通过** |

→ 只有**完全关闭 cuDNN** 能跑。落地方式是在环境层加 `sitecustomize.py`
（`patches/b200-cudnn-disable.sitecustomize.py`）—— 刻意**不改任务代码**，可编辑区必须保持 pristine。

**代价很大**：conv 退回原生 kernel，实测 **2m26s / epoch**（resnet56/CIFAR-100/bs128）。
任务脚本注释写的是"~20 min on single GPU"（指 200 epoch 全程）→ **我们慢了约 24 倍**。
200 epoch ≈ 8.1 h/setting，全量 ≈ 73 h。**所以这个任务在本机技术上通了、经济上不划算**，
真要跑要么等 torch 修好 sm_100 的 cuDNN，要么去有容器运行时的机器上用官方预构建镜像。

### 🟠 14. 路径翻译只作用于 `.sh`，不作用于 python 里的默认值；且 build 与 run 对 `/data` 的解析不一致

两个连锁问题，都只在 local 模式出现：

1. `custom_loss.py` 的 `--data-root` 默认值 `/data/cifar` 写在 **python 源码里**，
   而路径翻译只重写 `.sh` 脚本 → 容器路径原样漏到宿主。容器模式下 `/data` 是真 bind mount 所以无碍。
2. 更麻烦的是 `data_deps` 声明 `host_path={data_root}/pytorch-vision ↔ container_path=/data`，
   所以**运行时** `/data/cifar` 被解析成 `{data_root}/pytorch-vision/cifar`；
   但 **build 时**的下载实际落在 `{data_root}/cifar`。两侧不一致 → `Dataset not found or corrupted`。
   → 解法：把 `{data_root}/pytorch-vision/{cifar,fmnist}` 软链到 `{data_root}/{cifar,fmnist}`。

## 评分内部机制（实测反解，我们改造的基础）

用一条合成的 `selfcheck:kmeans-replica` 行（复制 kmeans 的复现值、`is_final=true`）跑通完整打分：

```
  Setting | Score          Term Details:
  --------+------            [blobs] ari_blobs:        raw=0.9354 -> 0.500 (bounded_power, gamma=2.07)
  blobs   | 0.333            [blobs] silhouette_blobs: raw=0.6672 -> 0.000 (bounded_power, gamma=0.34)
  moons   | 0.167            [moons] ari_moons:        raw=0.4811 -> 0.000 (gamma=1.00)
  digits  | 0.500            [digits] ari_digits:      raw=0.5344 -> 0.500 (gamma=1.11)
  --------+------
  Task Score (gmean) | 0.303
```

推出的确切语义：

1. **`0.500` = best baseline 锚点（即 0–100 制的 50），`0.000` = worst baseline** —— survey 的推断得到直接证实。
2. **term → setting：算术平均**。blobs (0.5+0.5+0.0)/3 = 0.333 ✓；moons (0+0+0.5)/3 = 0.167 ✓。
3. **setting → task：几何平均**（`Task Score (gmean)`）。(0.333·0.167·0.5)^⅓ = 0.303 ✓。
   → ⚠️ **任何一个 setting 得 0，整个 task 分就是 0**。这是对"不迁移"的极强惩罚，
   也是一个脆弱点：单点失败即归零，方差极大。论文里改成算术平均的是 **area 层**聚合，
   **task 内的 setting 聚合仍是几何平均** —— 两个层级别混。
4. `bounded_power` 每项**反解一个 gamma**，使 ref（best baseline）恰好映射到 0.5。
   当 ref 撞上指标理论上界时退化：`solve_gamma: r(ref)=1.0000 is degenerate ... Falling back to gamma=1`
   （`ari_moons` 的 best baseline 就是 1.0）。
5. `mlsbench score <task> --anchors` 可以**完全离线**查 worst/best 锚点，不跑任何训练。

## 复现证据（数值）

> 📄 **逐任务的完整实验记录见 `m0-experiments.md`** —— 那里有 5 个任务各自的命令、规模、
> 全部实测数值 vs 官方、墙钟、日志位置。**复现度按任务分层，不要一概而论**：
> 按 `(model, seed)` 对齐后：clustering 9/9、symbolic-regression 9/9、nas 20/21 全部逐位一致，
> scaling-law 只有 `xgboost` 有真实偏差。**注意官方 nas 用 seed 0–4、symreg 用 42/123/456，
> 且锚点取的是 `mean` 行** —— 拿单 seed 去对 `mean` 会得出错误的"不可复现"结论（我犯过）。

`ml-clustering-algorithm` / kmeans / seed 42，我们的运行 vs 官方 `leaderboard.csv`：

| 指标 | 我们 | 官方 | |
|---|---|---|---|
| ari_blobs | 0.9353907809331388 | 0.935391 | ✅ 且为 best 锚点 |
| silhouette_blobs | 0.66717689405253 | 0.667177 | ✅ 且为 worst 锚点 |
| ari_moons | 0.4811166491867085 | 0.481117 | ✅ worst 锚点 |
| ari_digits | 0.5344065110201505 | 0.534407 | ✅ best 锚点 |

`llm-scaling-law-discovery` / xgboost：`r2_sld_vocab=0.981847`（官方 best 锚点 0.9814）。
→ **hidden 设定 `sld-lrbsz` 上所有 4 个 baseline 的 R² 都是负的**（best = −0.0498，worst = −413.7）。
连 `human_exact`（照抄论文闭式解）都不迁移。这个事实对我们的 open-ended 设计很重要。

原始 leaderboard 全部 140 份已备份到 `$SCRATCH/leaderboard-pristine/`，
运行后已还原；我们的运行结果存在 `docs/m0-evidence/`。

## 安装步骤（可重跑）

```bash
export UV_CACHE_DIR=$SCRATCH/uv-cache
uv venv --python 3.10 $SCRATCH/venv-m0
source $SCRATCH/venv-m0/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1 torchvision
uv pip install numpy scipy scikit-learn pandas pyyaml packaging      # packaging 必须手动补

cd $SCRATCH/survey/mls-bench/code/MLS-Bench
uv pip install -e ".[agent]"

curl -fsSL -o /tmp/miniforge.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/miniforge.sh -b -p $SCRATCH/miniforge3
export PATH=$SCRATCH/miniforge3/bin:$PATH

sed 's/^container_runtime: docker/container_runtime: local/' configs/react.yaml > configs/local.yaml

# 三个 patch（见下）+ holdout staging，然后：
export MLSBENCH_TORCH_VERSION=2.9.1 MLSBENCH_TORCHVISION_VERSION=0.24.1 MLSBENCH_TORCH_CUDA=cu130
mlsbench build <pkg> --config configs/local.yaml
$SCRATCH/run_baselines.sh <task> 42     # 我们的串行 driver
mlsbench score <task> --anchors
```

**所有长命令进 tmux。** 三个 patch 都带 `MLS-BENCH-PATCH(ai4science-bench)` 注释标记，
原始文件备份在 `$SCRATCH/{cli,tools}.py.orig`。

## 上游可回报的 issue（4 条，都有可复现步骤）

1. torch 2.5.1 不可安装（cudnn 9.1.0.70 被撤）→ local 后端 35/66 包全废
2. `holdout/` 不在 repo → 15 个 task 的 parser `import dgp` 失败；且缺 held-out 数据时**退出码仍为 0**
3. 同 group test_cmds 并发导致 `.local_scripts` 覆盖（race，稳定复现）
4. `extra_files` 在 local 模式失效；`packaging` 未声明；默认 `configs/config.yaml` 不存在


## 状态

- [x] torch cu130 on B200 验证
- [x] mlsbench 安装 + CLI 可用（补 packaging）
- [x] conda 后端解锁（Miniforge3）
- [x] 三个 local-mode patch（race / extra_files / torch override）
- [x] holdout 通用 staging（15 task）
- [x] 评分链路端到端验证 + 内部语义反解
- [x] `ml-clustering-algorithm` 全 baseline 复现
- [x] `llm-scaling-law-discovery` 全 baseline + 锚点
- [x] `optimization-nas` 全 baseline + 锚点（random_search 93.13 / rea 93.35 / bananas 92.90 on CIFAR-10）
- [x] `ml-symbolic-regression` 全 baseline + 锚点（lexicase_gp 在 nguyen10 上拿到 r2=1.0）
- [x] **M0 = 4/4**；四个任务的 leaderboard 已还原到 pristine 并同步清了 WAL
- [x] `cv-classification-loss` 管线打通（1 epoch 出 TEST_METRICS），但需关 cuDNN 且 ~8.1h/setting → 留作 M4，不在本机跑全量
