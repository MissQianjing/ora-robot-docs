"""Load model tensors only from a completed DCP folder and export the Ora BF16 contract."""

import argparse
import json
from pathlib import Path

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

from repro.reference import CKPT, Policy
from repro.training.export import export_weights
from repro.training.model import build


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("dest", type=Path)
    a = ap.parse_args()
    info = json.loads((a.path / "ready.json").read_text())
    if info["init"] != "qwen" or not info["step"]:
        raise ValueError("expected a completed 9B update")
    m = build(Policy(CKPT), "qwen", "cpu")
    state = {"policy." + k: v for k, v in m.state_dict().items()}
    dcp.load({"model": state}, checkpoint_id=a.path, planner=DefaultLoadPlanner(allow_partial_load=False), no_dist=True)
    export_weights({k.removeprefix("policy."): v for k, v in state.items()}, a.dest, info)


if __name__ == "__main__":
    main()
