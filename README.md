# MLS-Bench-Repro

An independent attempt to **reproduce MLS-Bench baselines on a single Blackwell (B200) GPU with no
container runtime**, plus a code-level audit of its evaluation integrity and a design sketch for a
more open-ended successor.

📖 **Rendered reports: https://skyllwt.github.io/MLS-Bench-Repro/**

Upstream: [MLS-Bench](https://github.com/Imbernoulli/MLS-Bench) ([arXiv:2605.08678](https://arxiv.org/abs/2605.08678)) ·
[ResearchClawBench](https://github.com/InternScience/ResearchClawBench) ([arXiv:2606.07591](https://arxiv.org/pdf/2606.07591))

> **Scope.** This reproduces the **human baselines** shipped with each task — i.e. `mlsbench baseline`
> — and verifies the scoring pipeline end to end. It does **not** run `mlsbench agent`: no LLM ever
> attempted a task here, and no model score in this repo was produced by us (leaderboard figures
> quoted from the papers are labelled as such). Across all 140 shipped leaderboards there are
> **0 non-baseline rows** from our runs.
>
> Every measured claim carries a command, a number, or a `file:line`. Infrastructure identifiers
> (host names, cluster paths, internal URLs) have been genericised to `<POD>` / `$PERSIST` / `$SCRATCH`.

---

## Headline findings

### 1. The local (no-container) backend cannot build 35 of 66 packages today

`_conda_base_install_cmds` emits
`pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121`.
That resolve fails: torch 2.5.1's transitive `nvidia-cudnn-cu12==9.1.0.70` **is still live on PyPI
(`yanked=False`, verified) but is absent from the cu121/cu124 wheel indexes** (their 9.x listing
jumps `9.0.0.312 → 9.1.1.17`), and `--index-url` is *exclusive*, so pip cannot fall back to PyPI.
35 of 66 `pkg_configs` pin torch 2.5.1. Docker/Apptainer users never notice — they get prebuilt
images, which is presumably why the HF dataset ships 576 GB of `.sif`.

**Parity-preserving fix**: append `--extra-index-url https://pypi.org/simple`. torch stays at
2.5.1, so numbers remain comparable. See `patches/mlsbench-local-mode.cli.patch`.

### 2. The shipped baselines DO reproduce — but only if you compare like with like

MLS-Bench normalises scores against *worst baseline → 0, best baseline → 50*, recomputed live from
`leaderboard.csv`. So the anchors are only as inheritable as the baseline rows behind them. We
re-ran the baselines and compared **matching on `(model, seed)`** and at the precision the shipped
CSV actually stores:

| Task | official seeds | ours, bit-identical | note |
|---|---|---|---|
| `ml-clustering-algorithm` | 42 | **9/9** ✅ | deterministic |
| `ml-symbolic-regression` | 42, 123, 456 (+`mean`) | **9/9** ✅ (seed 42) | GP, still exact |
| `optimization-nas` | 0–4 (+`mean`) | **20/21** ✅ | the one miss is a 5th-decimal mean-of-rounded artifact |
| `llm-scaling-law-discovery` | 42 | `kernel_ridge` **12/12** ✅ · `human_exact` 10/12 · `sldagent_style` 8/12 · **`xgboost` 0/12** | misses are 1e-5 except xgboost (4e-4 … 1e-2) |
| `cv-classification-loss` | 42 | not run in full (see #4) | |

**The only genuine deviation is `xgboost`** (library version), plus two curve-fitting baselines
differing in the 5th–6th decimal. Everything else is bit-exact.

> ⚠️ **We got this wrong first time round and want to be explicit about it.** An earlier revision of
> this README claimed nas and symbolic-regression were "0/9, order-of-magnitude" irreproducible.
> Both were artefacts of our own comparison: (a) their anchors are built from **`mean` rows over a
> specific seed set** (0–4 and 42/123/456), and we were diffing a single seed-42 run against that
> mean; (b) we formatted with `%.6f` while the CSV stores fewer digits, so `45.46666…` vs `45.4667`
> read as a mismatch. Matching on `(model, seed)` and respecting stored precision, they reproduce.

**The real usability finding**: `leaderboard.csv` interleaves per-seed rows and an aggregate `mean`
row in the same table with no schema hint, and records nothing about the environment that produced
them. A naive diff therefore yields a confident false "not reproducible" — as ours did. Recording
the seed set and the library versions alongside the anchors would have prevented it.

### 3. Four tasks have shortcuts that bypass the science — three hand over the answer

⚠️ **These four are static code audits, not executed exploits.** We traced the code paths; we did
not submit any of them as an agent solution. The score figures below are *derived* — from the code
plus a re-implementation of the scoring maths — and should be read as estimates awaiting an actual
run, not measurements.

| Task | Shortcut | Estimated cost (not executed) |
|---|---|---|
| `llm-scaling-law-discovery` | **Download the ground truth.** The editable block runs at module scope with no network isolation on any of the three runtimes, `datasets` is installed, and the held-out `dgp.py` docstring names the HF dataset id *and* revision | ~10 lines → score **1.0000** |
| `ml-clustering-algorithm` | **Copy the unregistered baseline sitting in the task directory** (`edits/spectral.edit.py`, 34 lines, not listed in `config.json`'s `baselines`) | task score 0.3545 → **0.5561**, beating every official baseline |
| `optimization-nas` | **Unlimited oracle queries** — `queries=<n>` is parsed and then consumed by nothing in the repo | exhaust all 15,625 architectures |
| `cv-classification-loss` | **Branch per setting** — `os.environ['ENV']` is the test_cmd label *including the hidden one*, and `sys.argv` carries `--arch/--dataset` | ~3 lines; the hidden setting stops existing |

Plus two methodology issues: `cv-classification-loss` scores *best test accuracy over 200 epochs on
the full test split* (test-set model selection baked into the metric), and
`ai4sci-inverse-diffusion-algo` scores `chi2` in the wrong direction (should be `|chi2 − 1|`).

**Counter-example worth copying**: `ml-symbolic-regression` seals its boundary properly — closed-form
targets in a host-only module, only samples inside the container, and a **salted hash** for the
benchmark token so the famous name (`Nguyen-7`) cannot be recovered. The defence exists; it just
isn't applied uniformly.

### 4. cuDNN in torch 2.9.1+cu130 segfaults on B200 (sm_100)

`conv.py:543 _conv_forward` → SIGSEGV. Ruled out, each by experiment: `num_workers=0` +
`pin_memory=False`, `OMP_NUM_THREADS`, 63 MB `/dev/shm`, `cudnn.benchmark=False`,
`allow_tf32=False`, `deterministic=True`. Only `cudnn.enabled=False` works — at **24× slowdown**
(162 s/epoch), which makes the 200-epoch tasks impractical on one card.

### 5. Six more sharp edges

`holdout/` (the held-out ground truth) is **absent from the repo** and 15 tasks' parsers
`import dgp` from it — it is recoverable from two different `harbor/` paths, which also means the
hidden-setting answers *are* in the public tree · concurrent `test_cmds` in one group clobber each
other's path-translated scripts (nondeterministic `cd /workspace` failure) · `extra_files` is
ignored in local mode · `packaging` is undeclared · the default `configs/config.yaml` does not exist
· the leaderboard WAL silently resurrects rows you deleted out of band. Details and fixes:
[`reports/m0-runbook.md`](reports/m0-runbook.md).

---

## Layout

```
reports/     调研 + M0 实验记录 + 设计（markdown 原件）
docs/        同上渲染成的静态站点（GitHub Pages 源）
evidence/    4 份跑出来的 leaderboard.csv + 11 份运行日志
patches/     3 个 patch：local-mode 修复（cli/tools）+ B200 cuDNN workaround
scripts/     baseline driver 与各任务 pipeline
```

Reading order: `reports/m0-experiments.md` (what ran, what came out) →
`reports/m0-runbook.md` (how to reproduce, every pitfall) →
`reports/open-ended-conversions.md` (per-task audit + redesign) →
`reports/benchmark-design.md` + `reports/adr-0001-edit-space.md` (the design argument).

## Environment

Single NVIDIA B200 183 GB (sm_100), driver 580.126.09, CUDA 13.0 · no docker/podman/apptainer →
`container_runtime: local` + Miniforge3 · torch 2.9.1+cu130 (or 2.5.1+cu121 with the index fix) ·
**seed 42 only** — multi-seed anchors are still to do.

## Status / not done

- **Running the agent** — the whole point of the benchmark is untested here. `mlsbench agent` was
  never invoked; `runs/` is empty and no leaderboard carries a non-baseline row.
- **Empirically confirming the four shortcuts in §3** by actually submitting them and reading the
  resulting score. Until then they remain static findings.
- Re-running the remaining baselines across each task's **full official seed set** (nas 0–4,
  symbolic-regression 42/123/456) so the `mean` anchors can be checked, not just the seed-42 rows.
- `cv-classification-loss` at full 200 epochs (blocked on the cuDNN issue above).

## A note on the audit

The shortcut findings in §3 concern a public benchmark's evaluation integrity. They are published
here as a reproduction report; the constructive half (how to close each hole) is in
`reports/open-ended-conversions.md`. Upstream has not been contacted yet.

No license file yet — treat as all-rights-reserved until one is added.
