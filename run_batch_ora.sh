#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$base:$base/third_party/ora_repro:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export ORA_ATTENTION=${ORA_ATTENTION:-sdpa}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONDONTWRITEBYTECODE=1
exec python -um robot_vl_pipeline.batch_ora "$@"
