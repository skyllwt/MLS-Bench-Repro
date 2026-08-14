#!/usr/bin/env bash
# 用 torch override 重建 GPU 包，并当场验证 B200 上真能算
export PATH=$SCRATCH/miniforge3/bin:$PATH
source $SCRATCH/venv-m0/bin/activate
export PATH=$SCRATCH/miniforge3/bin:$PATH
export MLSBENCH_TORCH_VERSION=2.9.1
export MLSBENCH_TORCHVISION_VERSION=0.24.1
export MLSBENCH_TORCH_CUDA=cu130
cd $SCRATCH/survey/mls-bench/code/MLS-Bench

for p in pytorch-vision naslib; do
  echo "######################## BUILD $p ########################"
  timeout 5400 mlsbench build "$p" --config configs/local.yaml --force 2>&1 | tail -20
  echo "BUILD_${p}_STATUS=${PIPESTATUS[0]}"
  "$SCRATCH/miniforge3/envs/mlsbench-$p/bin/python" -c "
import torch
print('[$p] torch', torch.__version__, 'arch_tail', torch.cuda.get_arch_list()[-3:])
x = torch.randn(512, 512, device='cuda')
print('[$p] GPU matmul OK', (x @ x).sum().item())
" 2>&1 | tail -3
done
echo M0_BUILD_GPU_DONE
