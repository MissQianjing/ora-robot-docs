"""Compare the smoke run's resumed model, optimizer and frozen vision weights."""

import json
import sys
from pathlib import Path

import torch


def equal(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if isinstance(x, torch.Tensor):
        return torch.equal(x, y)
    return x == y


def verify(root):
    def load(name):
        return torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)

    torch.set_num_threads(4)
    resume = equal(load("resumed"), load("uninterrupted"))
    mid, rl = load("mid")["model"], load("b16")["model"]
    changed = [k for k in mid if not torch.equal(mid[k], rl[k])]
    frozen = [k for k in mid if k.startswith("model.visual.")]
    if not resume or not frozen or set(changed) & set(frozen) or "lm_head.weight" not in changed:
        raise RuntimeError("resume or freeze regression")
    print(
        json.dumps(dict(resume_exact=resume, vision_tensors_unchanged=len(frozen), policy_tensors_changed=len(changed)))
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
