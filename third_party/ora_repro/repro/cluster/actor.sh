#!/usr/bin/env bash
# Use the simulator/training Python. The patched SGLang engine is a separate child.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${ACTOR_GPU:?one local GPU id}" "${ACTOR_INDEX:?global actor index}" "${OUT:?shared trainer output directory}"
export CUDA_VISIBLE_DEVICES="$ACTOR_GPU"
export SGLANG_PYTHON="${SGLANG_PYTHON:-$PWD/envs/sglang/.venv/bin/python}"
test -x "$SGLANG_PYTHON"
export PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor:$PWD/serving/sglang:${MILES_ROOT:-$PWD/.cache/miles}${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export ABC_SIM_CACHE_DIR=${ABC_SIM_CACHE_DIR:-$PWD/.cache/abc}
export ABC_MJB_CACHE=${ABC_MJB_CACHE:-$PWD/.cache/abc-scenes}
exec python -m repro.cluster.worker --out "$OUT" --index "$ACTOR_INDEX" "$@"
