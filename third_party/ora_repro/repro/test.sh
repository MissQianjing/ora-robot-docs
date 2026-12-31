#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source repro/env.sh
python -m pytest -q repro/test_reference.py repro/training/test_training.py \
  ora/tests/rl/rollout/test_sglang_protocol.py ora/tests/test_robot_state_content.py \
  ora/tests/inference/test_gripper_diagnostics.py ora/tests/inference/test_gripper_state_noise.py \
  ora/tests/robot/test_yamctl_parity.py ora/tests/robot/test_yam_gripper_mode.py \
  serving/sglang/omni_yam/tests/test_fast_ik.py
