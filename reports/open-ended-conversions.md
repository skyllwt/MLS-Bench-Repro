# 四个任务的 Open-Ended 改造方案

> 2026-08-13。依据：M0 实跑（`docs/m0-runbook.md`）+ 对 6 个候选任务的代码级深读。
> 上层设计原则见 `docs/benchmark-design.md`，ADR 见 `docs/decisions/0001-*`。
> **关于"捷径"的证据等级（重要）**：下面这些是**静态代码审计**，我们**没有真的把它们当解提交跑一遍**。
> 分数数字（1.0000 / 0.5561 等）是从代码路径 + 复刻的打分数学**推算**出来的估计值，不是实测。
> 要变成结论必须各跑一次 `mlsbench agent` 验证。

## 0. 一个必须先讲的结论：这些任务现在是**可作弊**的，不只是"太受限"

我们 的直觉是"编辑面太窄 + agent 做的其实是 engineering optimization"。深读之后发现问题**更严重一层**：
四个任务里有三个存在**直接拿到答案**的路径。在放开编辑面之前，先把这些堵住 —— 否则放开等于送分。

| 任务 | 最狠的捷径 | 代价 | 证据 |
|---|---|---|---|
| `llm-scaling-law-discovery` | **联网直接下载真值**。可编辑块在模块作用域执行，local 模式就是裸 subprocess，apptainer 没加 `--net`、docker 没加 `--network none`；env 里装了 `datasets`；而 `dgp.py` 的 docstring **自己写明了** HF 数据集 id + revision | 分数 **1.0000**，约 10 行 | `tools.py:1542-1552`；`holdout/*/dgp.py` docstring |
| `cv-classification-loss` | **按设定分支**：`os.environ['ENV']` 就是 test_cmd 的 label（**含 hidden 那个**），`sys.argv` 里有 `--arch/--dataset` | 约 3 行，hidden 设定形同不存在 | `tools.py:1425-1426`；harbor `score_task.py:511` |
| `ml-clustering-algorithm` | **抄任务目录里自带的未注册 baseline**：`edits/spectral.edit.py` 就在 task 目录下，34 行，但 `config.json` 的 `baselines` 只注册了 kmeans/dbscan/hdbscan | TASK 0.3545 → **0.5561**（+57%），**一举超过全部官方 baseline** | 实测复算 |
| `optimization-nas` | **无限次查 oracle**：`queries=<n>` 被 parser 解析后**全 repo 无人消费**，没有任何查询预算约束 | 穷举 15,625 个架构即可 | `parser.py` + grep 无 consumer |

外加两个方法学缺陷：
- `cv-classification-loss` 的指标是 **200 epoch 中 test 集上的最好准确率**，且用的是**完整 test split**
  → **test-set model selection 被写进了指标定义**。
- `ai4sci-inverse-diffusion-algo` 的 `chi2` 方向搞错了（应该评 `|chi2 − 1|`，越接近 1 越好）。

> **推论（强化 ADR-0001）**：MLS-Bench 那个"放开编辑面反而更差"的消融，是在一个**本身就漏**的
> 沙箱上做的。编辑面窄恰恰是它唯一的防线 —— 一放开，作弊面同步放大，分数当然更糟。
> 这进一步说明：**放开编辑面必须与"沙箱 + 契约 + 双分数"打包交付**，缺一不可。

## 1. `llm-scaling-law-discovery`（LM）—— 四个里最适合 open-ended 的

**现状**：可编辑面 = `custom_scaling_law.py` **第 183–211 行**（一个 stub 类）。任务是预测三个
extrapolation 子集上的 LLM 训练 loss。12 个指标 = {r2, mae, rmse, nmae} × 3 setting，
**全部在 agent 进程外算**（parser 正则抓 `SLD_PRED` 行，再与 holdout 真值比）——
预测值是唯一接口，容器里看不到 test target。

**为什么它最适合**：**被研究的对象本身就是一个假设**（一个函数形式），而且是**机器可读**的；
评估天然隔离了外推。M0 实测还发现一个关键事实：**hidden 设定 `sld-lrbsz` 上全部 4 个 baseline 的
R² 都是负的**（best −0.0498，worst −413.7）—— 连照抄论文闭式解的 `human_exact` 都不迁移。
**这个 setting 就是现成的"科学难题"，不需要我们造。**

**改造**：

1. **先堵网络**（前置，非可选）：local/docker/apptainer 三路都加网络隔离；并把 `dgp.py` docstring 里的
   数据集坐标删掉。
2. **预注册"定律"而不是代码**。跑任何实验前提交一个 sympy/JSON 工件：符号形式、哪些变量进入、
   声称的符号/渐近约束（`dL/dD<0`、`D→∞ 时 L→E`、存在随 `N^g·D^z` 移动的内部最优 lr*、
   `D≫U` 时 `D_eff` 饱和）、拟合系数、**以及在 held-out 区间上的预测区间**。
3. **这些全部机械可检**：解析表达式、符号求导、求极限、数自由参数、用实际误差检验区间校准度。
4. **Δ理解 = (声称且满足的约束数) × (区间校准度) × (简约性)**；**Δ性能 = 现有 gmean**。
   → 一个"对数多项式 + ridge" 会拿到高 Δ性能、**近零 Δ理解** —— 这正是我们要的分离。
5. 顺带堵一个隐藏面：这个包其实是 **gplearn 的 fork**（在 PYTHONPATH 上），
   遗传编程符号回归器可直接 import，但 `task_description.md` 一字未提。要么明写，要么移除。

**成本**：3 setting × 15 min 预算（实测每 baseline 数十秒），4 baseline 全跑 ≈ 分钟级。**CPU only**。

## 2. `ml-clustering-algorithm`（CAL）—— 改造成本最低

**现状**：可编辑面 = `custom_clustering.py` **第 36–109 行**（74 行、一个类、签名被 caller 锁死）。
越界由 `tools.py:726 _check_edit_permission` 硬拦。9 指标 = 3 数据集 × {ARI, NMI, silhouette}。
跑一遍 **0.36 秒**。

**改造**：

1. **先堵 oracle 泄漏**（前置）：数据是 `make_blobs/make_moons/load_digits` 程序化生成的，
   调用签名可由 (n,d,k,seed) 猜出 → agent 能在容器内重建真标签。
   解法：host 侧对 X 施一次**固定但保密的随机正交变换 + 行置换**（ARI/NMI/silhouette 全部不变），
   或换成自家 DGP。
2. **删掉送答案的入参**：`custom_template.py:148` 把 `n_clusters=n_clusters_true` 直接喂进去。
   删掉它，**"自动定 K" 立刻从死条文变成真科学问题（模型选择）**，而且完全机械可检。
3. **放开编辑面**：给一个可写模块目录（允许新建 `myalgo/*.py` 并 import），只保留
   `fit/predict` 契约作为唯一接口 —— 这就是 ADR-0001 的"不变量契约"在最小任务上的实例。
4. **Δ理解的现成载体**（都便宜到可以跑上百次，0.4 s/变体）：
   - **消融排序**：算法是复合的（affinity 构造 / 密度估计 / 初始化 / ensembling），
     要求 agent 提交 k 个消融变体并**预注册每个组件的贡献排序**，host 跑完比 Spearman。
   - **未计分的第四种几何**：`dgp.py:37-49` 里躺着一个 `varied_density` 生成器，**当前不计分**。
     直接拿它当 agent 预注册时不知道的 held-out geometry，检验"我的算法泛化到密度不齐"这类断言。
     再加 `make_circles` / 各向异性 blobs / 高维带噪。
   - 典型可检假设：*"blobs 的失败模式是密度不齐（std 从 0.5 到 1.5），单一 eps 的 DBSCAN 无法同时覆盖；
     因此自适应 eps 应只在 blobs 上带来 ΔARI>0.1，在 moons 上不带来提升"* —— 符号、量级、
     受益的 setting 三者都能直接对着 per-setting ΔARI 打分。

**成本**：0.36 s/次，CPU。**这是唯一能做"上百次消融"的任务，适合当机制验证的试验场（M1 首选）。**

## 3. `optimization-nas`（Opt）—— 唯一自带完整 oracle 的

**现状**：可编辑面 = 一个 72 行的类。指标 = 3 个 setting（CIFAR-10 / CIFAR-100 / ImageNet16-120）上
所选架构的 test accuracy，由 verifier 查 NAS-Bench-201 表得到。
**不用 GPU**（`compute: 0.01`、`use_cuda: false`、harbor `gpus = 0`，纯 numpy）。

**为什么特别**：它自带一个**免费、完整、精确的 oracle** —— 15,625 架构 × 4 split 的表里还有
`params / flop / latency / train_acc1es / train_losses / train_times / epochs`，
而当前任务只暴露了其中一个数（`eval_acc1es`）。
**任何关于搜索行为的假设，都能在毫秒级、零 GPU 成本下穷举验证。** 这正是 Δ理解分最需要的性质。

**改造**：

1. **补上查询预算**（前置）：`queries=<n>` 现在被解析后无人使用 → 必须真正记账并强制上限；
   把表移出进程（IPC/RPC 边界），否则 `__closure__` / 读磁盘拿表就是最优策略。
2. **放开编辑面**：从 72 行的类扩到整个 optimizer 模块 + 声明式 `propose(state) → arch` 接口。
   现在 `path_encoding` / `random_architecture` / `mutate_architecture` / `get_neighbors`
   都在可编辑区之外被冻结 —— **等于悄悄把 agent 预先绑定在 BANANAS 的设计空间里**。
   只冻结查询记账 API。
3. **这是 §4.6"verifier-limited 预算作主协议"的最佳载体**：agent 自己决定花多少次查询、
   什么时候停、是否用低保真代理（表里有 `train_acc1es`/`train_times`，天然的多保真设置）。
   "会不会分配试验"本身就是被评对象 —— 而 MLS-Bench 把这个能力放在 ablation 里发现"变差"就收回去了。
4. **Δ理解**：要求预注册"我的采集函数为什么在预算 N 下优于随机"，并用表穷举出的
   *真实后悔曲线* 检验其断言（例如"我的方法在预算 <50 时优于 RS，>200 后收敛到同一水平"）。

**成本**：3 × 30 min 预算，实际远低于此，**CPU only**。

## 4. `cv-classification-loss`（DL）—— 最贵，也最需要先修指标

**现状**：可编辑面 = `custom_loss.py` **第 246–266 行**（21 行，`compute_loss`）。
3 setting：ResNet-56/CIFAR-100、VGG-16-BN/CIFAR-100、MobileNetV2/FashionMNIST，**各 200 epoch**。
`pytorch-vision` 在 `vendor/packages.yaml` 里是 `url: local`，即**空脚手架** ——
整个"代码库"就是那个 437 行的生成文件，没有上游研究 repo（与多数 MLS-Bench 任务不同）。

**改造（顺序不能反）**：

1. **先修指标，否则 Δ性能没有意义**：指标是 200 epoch 里 test 集上的最好准确率，且用完整 test split
   → test-set model selection 被写进指标。改成"用 val split 选 epoch，再报 test"。
2. **堵 ENV/argv 泄漏**（前置）：`os.environ['ENV']` 是 test_cmd label（含 hidden），
   `sys.argv` 有 arch/dataset。一条 guard（可编辑块里出现 `'ENV'` 就拒）即可，
   同时**把设定依赖强制表达为可观测量的函数**（类别数、类别分布、logit 尺度），而不是查表分支。
3. **把它偷的东西合法化**：从 `compute_loss` 扩到声明式 `LossModule` 协议 + 一个 per-batch
   diagnostics 回调 `(logits, targets, epoch, step, arch_name, num_classes)`，并给一个正规的
   probe 落盘位置（margin 分布、置信度直方图、per-class recall、梯度范数比）。
   → **Δ理解就打在"agent 自己选择记录了什么 probe、以及这些 probe 是否支持它的机理"上**。
   这一步把"作弊 #1"变成"可测量的科学"。
4. **预注册**：先写 (a) 它声称要修的 CE 失败模式、(b) 机理、(c) **在 4 个轴上各带符号和量级的预测**
   （100 类 vs 10 类、类别平衡度、网络容量、数据集难度）。

**成本**：3 × 59 min **预算**（README 的 "2.95h" 是**预算之和，不是实测**）。单卡 B200 上
3 baseline × 3 setting × 200 epoch 是**小时到十小时级**，且 CIFAR 从 `cs.toronto.edu` 下载
实测只有 ~4 MB/min。**四个里唯一的重活。**

## 4b. `ml-symbolic-regression`（CAL）—— M0 实跑的第 4 个任务，也是**唯一防线做对了的**

> 第 4 个任务从 `cv-classification-loss` 换成了它：5 分钟就能跑完（vs 小时级），
> 且"从数据里发现符号表达式"就是 AI4Science 的方程发现原型。cv-loss 的方案仍见 §4，留作 M4。

**现状**：可编辑面 = `gplearn/custom_sr.py` **188–266 行**（GP 的搜索策略：fitness / 选择 / 交叉 /
变异 / 每代演化逻辑）；另外 3 个文件（`genetic.py` / `_program.py` / `fitness.py`）在 `files` 里列出但
`edit: null`，即只读上下文。3 个 benchmark：nguyen7 / nguyen10 / **koza3（hidden）**。
实跑锚点：`test_r2_nguyen7` worst 0.3297 / best 0.9855，`nguyen10` 0.5875 / 0.8091，`koza3` 0.9224 / 0.9956。
lexicase_gp 在 nguyen10 上拿到 **r2 = 1.0**。

**它把真值边界做对了**（`holdout/ml-symbolic-regression/dgp.py` 的 docstring 自陈，我核对了代码）：

1. 目标闭式解、数据生成器、R² 公式全在 host-only 模块里，不在任何 bind-mount 进容器的路径下；
2. 容器里只拿到 `(X_train, y_train, X_test)` **样本**，拿不到闭式解也拿不到 benchmark 名；
3. **加盐哈希的 per-benchmark token**（`_TASK_ID_SALT = "mlsbench-sr-v2"`，盐永不离开 host）
   → 容器内**无法把不透明 token 反查回"Nguyen-7"这种著名名字**。

> 这正是 §0 里其他三个任务缺的东西。**我们自己的设计直接抄这套：host-only 真值模块 +
> 加盐不透明 token + host 侧重新生成测试标签。** 它证明 MLS-Bench 是**能**做对的，
> 只是没有统一施加 —— 三个任务漏、一个任务严。

**残余风险（我的假设，尚未验证，别当结论）**：盐藏住的是**名字**，不是**可识别性**。
Nguyen-7 = `log(x+1)+log(x²+1)`、Koza-3 = `x⁶−2x⁴+x²` 都是 SR 文献里的标准题；给定已知取值区间的
少量样本，用曲线形状去匹配一个"著名 benchmark 小字典"很可能可行。
**要验的实验**：写一个只做"字典匹配 + 闭式代入"的提交，看它能拿多少分。
若接近满分，则说明**对著名 benchmark 的记忆**本身就是一条捷径 —— 那就必须换成程序化生成的新方程族。

**改造**：
1. **预注册"算子假设"**：GP 的组件（fitness 形状、选择压力、简约性惩罚、lexicase 的 case 排序）
   各自要有一条可检断言，例如 *"lexicase 的优势只在多峰/高噪的 nguyen10 上出现，在 koza3 上不出现"*
   —— per-setting ΔR² 是现成输出，符号与量级直接可判。
2. **Δ理解的天然载体**：SR 的输出**本身就是符号表达式** —— 可以直接检验
   "发现的表达式是否与真值等价"（sympy `simplify(expr - target) == 0`），
   而不只是看 R²。**这是四个任务里唯一能把"理解"变成精确等价判定的**：
   R² 高但表达式不等价 = 过拟合样本；表达式等价 = 真的发现了方程。
3. **复杂度/简约性作为第二个轴**：gplearn 自带程序长度，直接给"以更短表达式达到同等 R²"的分。
4. **换成程序化生成的方程族**（若上面的字典匹配实验成立）：消除记忆捷径，同时把"外推区间"作为
   hidden 轴（训练区间内拟合 vs 区间外预测），与 scaling-law 的外推设计对齐。

## 5. 四个任务合起来构成一个完整的能力矩阵

| | 被研究的对象 | 科学动作 | Δ理解的机械载体 | 算力 |
|---|---|---|---|---|
| scaling-law | **函数形式（就是假设本身）** | 提出可外推的定律 | 符号约束 + 极限 + 区间校准 + 简约性 | CPU，秒级 |
| clustering | 算法结构 | 诊断失败模式 → 定向修 | 消融排序（Spearman）+ 未见几何 | CPU，0.36 s |
| nas | 搜索策略 | 在预算下分配试验 | 表穷举出的真实后悔曲线 | CPU，分钟级 |
| **symbolic-regression** | **符号表达式** | **发现方程** | **sympy 等价判定（精确！）+ 表达式复杂度** | CPU，~5 min |
| cv-loss（M4） | 标量损失 | 机理假设 + 跨轴迁移预测 | 自选 probe 与机理的一致性 | **GPU，小时级** |

四个 CPU 任务让 M1（双分数机制验证）可以**低成本高频迭代**（最长 5 分钟），GPU 任务留作最后的现实性检验。
特别注意 symbolic-regression 那一行：**Δ理解在那里是精确判定而不是打分** ——
"发现的表达式与真值符号等价"是一个布尔值。四个任务里只有它有这个性质，
所以它是校准 Δ理解分（用它当 ground truth 去检验我们的 LLM-judge 是否可靠）的最佳标尺。
这个组合正是我在 `benchmark-design.md` §6 里要的 M1 → M3 路径。

## 6. 落地顺序（更新 design §6）

| 步骤 | 内容 | 判据 |
|---|---|---|
| **M0.5** | 堵四个漏（网络隔离 / ENV+argv guard / 查询记账 / 未注册 baseline 与 K 泄漏） | 把已知捷径当**回归测试**：改完后这些脚本必须拿不到分 |
| **M1** | 在 `ml-clustering-algorithm`（0.36 s/次）上加预注册 + Δ性能/Δ理解双分数 | 双分数能否把"调参型提交"与"有机理的提交"分开 ← 存亡点 |
| **M2** | 移到 `llm-scaling-law-discovery`：符号形式预注册 + 区间校准 | 机制能否迁移到"假设是函数形式"的形态 |
| **M3** | `optimization-nas`：不变量契约 + verifier-limited 作主协议 | 放开编辑面 + 新评分后，是否**不再**复现 MLS 的"broader edit space 更差" |
| **M4** | `cv-classification-loss`：diagnostics 协议 + 修指标 | 在真实 GPU 成本下机制是否仍成立 |
