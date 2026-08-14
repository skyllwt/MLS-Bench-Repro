#!/usr/bin/env bash
# 跑一个 task 的全部 baseline（每个 baseline 一次跑完所有 label -> 单行 is_final=true）
set -u
TASK="${1:?task}"; SEED="${2:-42}"
export PATH=$SCRATCH/miniforge3/bin:$PATH
source $SCRATCH/venv-m0/bin/activate
export PATH=$SCRATCH/miniforge3/bin:$PATH
export MLSBENCH_TORCH_VERSION=2.9.1 MLSBENCH_TORCHVISION_VERSION=0.24.1 MLSBENCH_TORCH_CUDA=cu130
cd $SCRATCH/survey/mls-bench/code/MLS-Bench
BASES=$(python3 -c "import json;print(' '.join(json.load(open('tasks/$TASK/config.json'))['baselines']))")
echo "[driver] task=$TASK seed=$SEED baselines=($BASES)"
for b in $BASES; do
  echo "=============== [$TASK] baseline=$b ==============="
  timeout 10800 mlsbench baseline "$TASK" --name "$b" --seed "$SEED" --config configs/local.yaml 2>&1 \
    | grep -vE '^SLD_PRED|^CLUSTER_PRED|labels=[A-Za-z0-9+/=]{40,}' | tail -25
done
echo "[driver] anchors:"; mlsbench score "$TASK" --anchors 2>&1 | head -25
echo "DRIVER_DONE_$TASK"
