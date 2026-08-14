#!/usr/bin/env bash
# ml-symbolic-regression: build gplearn + 跑全部 baseline（纯 CPU，无 torch）
# 注意 WAL 卫生：out-of-band 还原 leaderboard.csv 后，下一次 Leaderboard.add() 会把 WAL 里的行
# 静默复活（实测发生过），所以还原时必须同时清 WAL。
export PATH=$SCRATCH/miniforge3/bin:$PATH
source $SCRATCH/venv-m0/bin/activate
export PATH=$SCRATCH/miniforge3/bin:$PATH
cd $SCRATCH/survey/mls-bench/code/MLS-Bench

WALDIR="/tmp/mlsbench-leaderboard-locks-$(id -u)"
echo "[wal] before: $(ls -1 $WALDIR 2>/dev/null | wc -l) files"

echo "######## BUILD gplearn ########"
timeout 3600 mlsbench build gplearn --config configs/local.yaml 2>&1 | tail -12
echo "BUILD_gplearn_STATUS=${PIPESTATUS[0]}"

echo "######## BASELINES ml-symbolic-regression ########"
$SCRATCH/run_baselines.sh ml-symbolic-regression 42

echo "[wal] after: $(ls -1 $WALDIR 2>/dev/null | wc -l) files"
ls -la "$WALDIR" 2>/dev/null | head
echo SYMREG_PIPELINE_DONE
