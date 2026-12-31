#!/usr/bin/env bash
# Run on a separate, compatible Linux CUDA 13 host in a clean shell, never after sourcing repro/env.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-abc-one}
case "$mode" in abc-one|abc-full|erqa-one|lmms-full) ;; *) echo 'Use abc-one, abc-full, erqa-one or lmms-full' >&2; exit 2;; esac
nvidia-smi -L | grep -q '^GPU ' || { echo 'No NVIDIA GPU' >&2; exit 1; }
[[ "${MUJOCO_GL:-}" != osmesa ]] || { echo 'Use a clean GPU shell' >&2; exit 1; }
export TMPDIR=/tmp UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ABC_MJB_CACHE="$PWD/.cache/abc-scenes-gpu"
ckpt=$PWD/.cache/models/policy-bf16
python3 -m repro.download --verify-only
gpu=${GPU:-0}
out=${OUTPUT_DIR:-"$PWD/outputs/ora-bf16-$mode-$(date -u +%Y%m%dT%H%M%SZ)"}
if [[ "$mode" == erqa-one || "$mode" == lmms-full ]]; then
    args=()
    if [[ "$mode" == erqa-one ]]; then args=(--tasks erqa --limit 1); fi
    CUDA_VISIBLE_DEVICES="$gpu" bash scripts/eval/run_ora_lmms_eval.sh --setup --backend sglang \
        --checkpoint "$ckpt" --startup-timeout 2400 --output-dir "$out" "${args[@]}"
else
    prefix="orarepro$$"
    args=()
    if [[ "$mode" == abc-one ]]; then args=(--tasks '^put_plastic_bottles_in_bin$' --seeds 0); fi
    trap 'scripts/playground.sh --stop --prefix "$prefix"' EXIT
    scripts/playground.sh --setup --prefix "$prefix" --checkpoint "$ckpt" --drafter none --precision bf16 \
        --engine sglang --no-view --no-prewarm --gpus "$gpu" --station-gpus "$gpu" --stations 1 \
        --max-clients 1 --station-port 8800 --port 8780
    PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python \
        -m ora.playground.suite "$out" --model 18371 --stations 8800 "${args[@]}"
fi
