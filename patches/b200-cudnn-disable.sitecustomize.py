# MLS-BENCH-ENV-PATCH(ai4science-bench), 2026-08-13
# torch 2.9.1+cu130 的 cuDNN 在 B200 (sm_100) 上做 resnet56 的 conv 时 SIGSEGV。
# 实测：cudnn.benchmark=False / allow_tf32=False / deterministic=True 都救不了，
# 只有完全 cudnn.enabled=False 才能跑通（resnet56 fwd+bwd OK）。
# 放在 sitecustomize 里是为了**不修改任务代码**（可编辑区必须保持 pristine）。
# 代价：conv 走原生 kernel，明显更慢，且数值与官方 leaderboard 不可比。
import os
if os.environ.get("MLSBENCH_DISABLE_CUDNN", "1") != "0":
    try:
        import torch
        torch.backends.cudnn.enabled = False
    except Exception:
        pass
