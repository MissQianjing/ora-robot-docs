#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source repro/env.sh
run_dir="${1:-$(mktemp -d .cache/train-check.XXXXXXXX)}"
mkdir -p "$run_dir"
echo "$run_dir"
mid=(python -m repro.training.train mid --init tiny --data repro/training/demo.jsonl)
"${mid[@]}" --steps 3 --out "$run_dir/mid.pt" | tee "$run_dir/mid.log"
"${mid[@]}" --steps 4 --resume "$run_dir/mid.pt" --out "$run_dir/resumed.pt" | tee "$run_dir/resumed.log"
"${mid[@]}" --steps 4 --out "$run_dir/uninterrupted.pt" | tee "$run_dir/uninterrupted.log"
rl=(python -m repro.training.train rl --init tiny --mid "$run_dir/mid.pt" --steps 1 --tokens 8 --turns 2 --chunks 2 --no-force-opening --max-attempts 1)
"${rl[@]}" --bandit --group 16 --out "$run_dir/b16.pt" | tee "$run_dir/b16.log"
python -m repro.training.verify "$run_dir" | tee "$run_dir/verify.log"
# A constant-reward group deliberately exits with a missed update.
if ! "${rl[@]}" --task put_plastic_bottles_in_bin --group 2 --out "$run_dir/abc.pt" | tee "$run_dir/abc.log"; then
  test -s "$run_dir/abc.pt"
  grep -q '"skip": "constant_reward"' "$run_dir/abc.log"
fi
