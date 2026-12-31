import json
import sys
from pathlib import Path

import torch
from torch import distributed as dist

from repro.reference import CKPT, Policy
from repro.training.data import episode, forward
from repro.training.model import build

from .context import install, partition
from .runtime import start, stop


def main():
    torch.set_num_threads(2)
    group, dp, device = start(int(sys.argv[1]))
    torch.manual_seed(123)
    p = Policy(CKPT)
    m = build(p, "tiny", device)
    f = Path("repro/training/demo.jsonl")
    row = json.loads(f.read_text().splitlines()[0])
    row["turns"] += [row["turns"][1], row["turns"][0]]
    d = episode(p, f.parent, row, 0, 0)

    def loss(hs, doc):
        return torch.nn.functional.cross_entropy(
            m.lm_head(torch.cat(hs)), torch.tensor([i for s in doc for i in s.ids], device=device), reduction="sum"
        )

    full = forward(m, p, d, 16384)
    ref = loss(full, d)
    ref.backward()
    grads = {k: v.grad.clone() for k, v in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    install(m)
    x, local, t, offset, _ = partition(d, p, group, device, 16384)
    x["pixel_values"] = x["pixel_values"].float()
    h = m.model(**x, use_cache=False).last_hidden_state[0]
    hs = [h[i] for i in t]
    err = (torch.cat(hs) - torch.cat(full[offset : offset + len(t)])).abs().max().detach()
    total = loss(hs, local)
    total.backward()
    total = total.detach()
    dist.all_reduce(total, group=group)
    dist.all_reduce(err, op=dist.ReduceOp.MAX, group=group)
    worst = 0.0
    for k, v in m.named_parameters():
        dist.all_reduce(v.grad, group=group)
        worst = max(worst, (v.grad - grads[k]).abs().max().item())
        torch.testing.assert_close(v.grad, grads[k], atol=3e-4, rtol=1e-3, msg=lambda msg: k + msg)
    torch.testing.assert_close(total, ref.detach(), atol=1e-4, rtol=1e-5)
    assert err < 1e-4
    if not dist.get_rank():
        print(
            json.dumps(
                dict(
                    cp=dist.get_world_size(group),
                    dp=dist.get_world_size(dp),
                    loss=total.item(),
                    reference=ref.item(),
                    max_hidden_error=err.item(),
                    max_grad_error=worst,
                    parameters=len(grads),
                )
            )
        )
    stop()


if __name__ == "__main__":
    main()
