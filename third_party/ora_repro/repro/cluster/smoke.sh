#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source repro/env.sh
run=${1:-$(mktemp -d .cache/cluster-smoke.XXXXXX)}
mkdir -p "$run"
echo "$run"
cpu=(bash repro/cluster/cpu.sh)
python -m pytest -q repro/cluster/test_contract.py
"${cpu[@]}" 2 repro.cluster.check 2
"${cpu[@]}" 4 repro.cluster.check 4
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m repro.cluster.check64
bash repro/cluster/local_nodes.sh "$run/agents"
mid=(repro.cluster.train mid --init tiny --data repro/training/demo.jsonl --cp 2 --steps 2 --save-every 1)
"${cpu[@]}" 4 "${mid[@]}" --out "$run/mid"
"${cpu[@]}" 4 "${mid[@]}" --out "$run/resume" --resume "$run/mid/step-000001-attempt-000001"
mid_path="$run/mid/step-000002-attempt-000002"
rl=(repro.cluster.train rl --init tiny --mid "$mid_path" --cp 2 --tokens 8 --turns 2 --chunks 2 --steps 1 --attempts 1)
"${cpu[@]}" 4 "${rl[@]}" --backend bandit --group 16 --out "$run/rl"
python -m repro.cluster.compare "$mid_path" "$run/resume/step-000002-attempt-000002" "$run/rl/step-000001-attempt-000001"
if ! "${cpu[@]}" 2 "${rl[@]}" --backend abc --task put_plastic_bottles_in_bin --group 2 --out "$run/abc" | tee "$run/abc.log"; then
    grep -Fq '"rewards": [0, 0]' "$run/abc.log"
    grep -Fq '"accepted": false' "$run/abc.log"
    test -f "$run/abc/step-000000-attempt-000001/ready.json"
fi
