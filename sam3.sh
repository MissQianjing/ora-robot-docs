#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/validation/tmp" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.sam3numpy:$PWD/.sam3deps:$PWD:$PWD/third_party/sam3"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$PWD/.sam3cache/hf/token}"
export TORCH_HOME="$PWD/.sam3cache/torch" HF_HOME="$PWD/.sam3cache/hf" XDG_CACHE_HOME="$PWD/.sam3cache"
export TRITON_CACHE_DIR="$PWD/.sam3cache/triton" CUDA_CACHE_PATH="$PWD/.sam3cache/cuda"
mkdir -p "$TMPDIR"
py="${SAM3_PYTHON:-python}"
if [[ "${1:-}" == login ]]; then umask 077; exec hf auth login; fi
if [[ "${1:-}" == download ]]; then
    exec "$py" - <<'PYTHON'
from huggingface_hub import hf_hub_download, get_token
from pathlib import Path
if Path("weights/sam3.pt").exists():
    raise SystemExit("weights/sam3.pt already exists, refusing to overwrite")
if not get_token():
    raise SystemExit("Log into an authorized Hugging Face account first (hf auth login).")
print(hf_hub_download("facebook/sam3", "sam3.pt", local_dir="weights"))
PYTHON
fi
if [[ "${1:-}" == contract ]]; then exec "$py" validation/sam3_contract.py; fi
if [[ "${1:-check}" == check ]]; then
    if (( $# )); then shift; fi
    exec "$py" -m robot_vl_pipeline.object_tracking.sam3_backend "$@"
fi
if [[ "${1:-}" == language ]]; then
    shift
    export PYTHONPATH="$PWD/.qwendeps:$PYTHONPATH"
    exec "$py" -m robot_vl_pipeline.language "$@"
fi
if [[ "${1:-}" == full ]]; then
    shift
    export PYTHONPATH="$PWD/.qwendeps:$PYTHONPATH"
    exec "$py" -m robot_vl_pipeline.full "$@"
fi
if [[ -f "${3:-}" ]] && grep -q dino_sam2 "$3"; then export PYTHONPATH="$PWD/.qwendeps:$PYTHONPATH"; fi
exec "$py" -m robot_vl_pipeline.preprocess "$@"
