#!/usr/bin/env bash
# Run once per environment. Leaves existing Torch/CUDA and the SGLang engine isolated.
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/ora-cluster-uv}
commit=8d587ecb10b1614a1f2fd95dbe1f917e58f8ba3d
miles=${MILES_ROOT:-$PWD/.cache/miles}
if [[ ! -e $miles ]]; then
  git init "$miles"
  git -C "$miles" fetch --depth=1 https://github.com/radixark/miles.git "$commit"
  git -C "$miles" checkout --detach FETCH_HEAD
fi
test "$(git -C "$miles" rev-parse HEAD)" = "$commit"
if [[ ${1:-} == cpu ]]; then
  source repro/env.sh
  uv pip install --python "$(command -v python)" --target .cache/mcore --no-deps megatron-core==0.20.1 triton==3.9.0
else
  python -c 'import torch, torchvision; assert torch.version.cuda and torch.__version__.split("+")[0]=="2.12.1"'
  req=$(mktemp)
  trap 'rm -f "$req"' EXIT
  grep -vE '^(torch|torchvision)==' repro/requirements.txt >"$req"
  uv pip install --python "$(command -v python)" -r "$req" megatron-core==0.20.1
  PYTHONPATH="$miles:$PWD" python -c 'from megatron.core import parallel_state; from miles.utils.types import Sample; import triton'
fi
