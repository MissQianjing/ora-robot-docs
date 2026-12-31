"""Compare small DCP test checkpoints after reconstruction, including Adam moments."""

import json
import sys
import tempfile
from pathlib import Path

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from repro.training.verify import equal


def read(root):
    if json.loads((root / "ready.json").read_text())["init"] != "tiny":
        raise ValueError("this diagnostic materializes the entire checkpoint")
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "state.pt"
        dcp_to_torch_save(root, dst)
        return torch.load(dst, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    a, b, c = map(lambda path: read(Path(path)), sys.argv[1:])
    assert equal(a, b)
    visual = [k for k in a["model"] if ".visual." in k]
    changes = [k for k, v in a["model"].items() if not torch.equal(v, c["model"][k])]
    assert visual and changes and not set(changes).intersection(visual)
    print(json.dumps(dict(resume_exact=True, frozen_vision=len(visual), rl_changed=len(changes))))
