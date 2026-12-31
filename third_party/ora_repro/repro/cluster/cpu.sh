#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source repro/env.sh
export PYTHONPATH="$PYTHONPATH:$PWD/.cache/mcore:$PWD/.cache/miles"
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec torchrun --standalone --nproc-per-node="$1" -m "${@:2}"
