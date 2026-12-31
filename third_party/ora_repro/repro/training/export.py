"""Export a trained 9B state with the released policy's key, shape and dtype contract."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from repro.reference import CKPT, Policy


def export(path, dest):
    state = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    if state["config"]["init"] != "qwen" or not state["step"]:
        raise ValueError("a trained full-size checkpoint is required")
    export_weights(state["model"], dest, {k: state[k] for k in ("step", "attempt", "config")})


def export_weights(weights, dest, provenance):
    Policy(CKPT)  # verify tokenizer/codec sidecars
    weights = dict(weights)
    with safe_open(CKPT / "model.safetensors", framework="pt") as release:
        if set(weights) != set(release.keys()):
            raise ValueError("state keys do not match published architecture")
        for name, w in weights.items():
            expected = release.get_slice(name)
            if list(w.shape) != expected.get_shape():
                raise ValueError(name)
            weights[name] = w.to({"BF16": torch.bfloat16, "F32": torch.float32}[expected.get_dtype()]).contiguous()
    dest.mkdir(parents=True, exist_ok=False)
    for file in CKPT.iterdir():
        if file.suffix in {".json", ".pt", ".jinja"}:
            shutil.copyfile(file, dest / file.name)
    (dest / "training_provenance.json").write_text(json.dumps(provenance, indent=2))
    save_file(weights, dest / "model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    export(a.path, a.dest)
