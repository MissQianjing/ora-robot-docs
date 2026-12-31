#!/usr/bin/env bash
# Two separate torchrun agents, each with two processes, on loopback.
set -euo pipefail
cd "$(dirname "$0")/../.."
source repro/env.sh
export PYTHONPATH="$PYTHONPATH:$PWD/.cache/mcore"
export NNODES=2 NPROC_PER_NODE=2 CP=2 CPU_TEST=1 GLOO_SOCKET_IFNAME=lo MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-29681}
root=${1:-$(mktemp -d .cache/two-nodes.XXXXXX)}
mkdir -p "$root"
echo "$root"
for i in 0 1; do
  NODE_RANK=$i bash repro/cluster/launch.sh mid --init tiny --data repro/training/demo.jsonl \
    --out "$root/train" --steps 1 >"$root/node$i.log" 2>&1 &
  pids[$i]=$!
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0 && test -s "$root/train/step-000001-attempt-000001/ready.json"
