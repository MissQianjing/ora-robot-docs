#!/usr/bin/env bash
# One invocation per machine. Static torchrun rendezvous, no SSH fan-out.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${NNODES:?set NNODES}" "${NODE_RANK:?set NODE_RANK}" "${MASTER_ADDR:?set MASTER_ADDR}" "${MASTER_PORT:?set MASTER_PORT}"
: "${NPROC_PER_NODE:=8}" "${CP:=64}"
if (( NNODES < 1 || NODE_RANK < 0 || NODE_RANK >= NNODES || NPROC_PER_NODE < 1 || CP < 1 || NNODES*NPROC_PER_NODE % CP )); then
  echo "invalid node rank or CP topology" >&2
  exit 2
fi
export PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor:$PWD/serving/sglang:${MILES_ROOT:-$PWD/.cache/miles}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
if [[ ${CPU_TEST:-0} != 1 ]]; then
  python -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= $NPROC_PER_NODE, 'insufficient visible CUDA devices'"
fi
echo "node=$NODE_RANK world=$((NNODES*NPROC_PER_NODE)) cp=$CP dp=$((NNODES*NPROC_PER_NODE/CP))"
exec python -m torch.distributed.run --nnodes "$NNODES" --nproc-per-node "$NPROC_PER_NODE" \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  --max-restarts 0 -m repro.cluster.train "$@" --cp "$CP"
