#!/usr/bin/env bash
# optimization-nas: build naslib 然后跑全部 baseline（纯 CPU，use_cuda:false）
export PATH=$SCRATCH/miniforge3/bin:$PATH
source $SCRATCH/venv-m0/bin/activate
export PATH=$SCRATCH/miniforge3/bin:$PATH
export MLSBENCH_TORCH_VERSION=2.9.1
export MLSBENCH_TORCHVISION_VERSION=0.24.1
export MLSBENCH_TORCH_CUDA=cu130
cd $SCRATCH/survey/mls-bench/code/MLS-Bench

echo "######## BUILD naslib ########"
timeout 5400 mlsbench build naslib --config configs/local.yaml --force 2>&1 | tail -20
echo "BUILD_naslib_STATUS=${PIPESTATUS[0]}"

echo "######## BASELINES optimization-nas ########"
$SCRATCH/run_baselines.sh optimization-nas 42
echo NAS_PIPELINE_DONE
