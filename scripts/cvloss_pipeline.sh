#!/usr/bin/env bash
# cv-classification-loss: 数据已就位，补完 build 后跑一个 baseline 的一个 setting 证明 GPU 通路
export PATH=$SCRATCH/miniforge3/bin:$PATH
source $SCRATCH/venv-m0/bin/activate
export PATH=$SCRATCH/miniforge3/bin:$PATH
export MLSBENCH_TORCH_VERSION=2.9.1
export MLSBENCH_TORCHVISION_VERSION=0.24.1
export MLSBENCH_TORCH_CUDA=cu130
cd $SCRATCH/survey/mls-bench/code/MLS-Bench

echo "######## BUILD pytorch-vision (数据已在，应很快) ########"
timeout 1800 mlsbench build pytorch-vision --config configs/local.yaml 2>&1 | tail -8
echo "BUILD_STATUS=${PIPESTATUS[0]}"

echo "######## 只跑一个 baseline 的一个 setting（证明 GPU 通路，非全量）########"
BL=$(python3 -c "import json;print(list(json.load(open('tasks/cv-classification-loss/config.json'))['baselines'])[0])")
LB=$(python3 -c "import json;print(json.load(open('tasks/cv-classification-loss/config.json'))['test_cmds'][0]['label'])")
echo "baseline=$BL label=$LB"
timeout 9000 mlsbench baseline cv-classification-loss --name "$BL" --label "$LB" --seed 42 \
  --config configs/local.yaml 2>&1 | tail -25
echo "BASELINE_STATUS=${PIPESTATUS[0]}"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo CVLOSS_PIPELINE_DONE
