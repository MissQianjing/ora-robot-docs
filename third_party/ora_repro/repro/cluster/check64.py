"""Linux fork test. One isolated Gloo world, one actual process per CP slot."""

import json
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5GatedDeltaNet

from .context import Context, attention, delta

P = 64


def worker(rank, path, gdn, att, x, ref, grads):
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=P, timeout=timedelta(minutes=4))
    lengths = [4 + i % 3 for i in range(P)]
    sizes = [n if i % 7 == 0 else 0 for i, n in enumerate(lengths)]
    n = lengths[rank]
    c = Context(dist.group.WORLD, lengths, sizes, [(n, bool(sizes[rank]))], rank)
    local = x.split(lengths, dim=1)[rank].clone()
    y = delta(gdn, local, c)
    cos = torch.ones(1, n, 4)
    z = attention(att, y, (cos, torch.zeros_like(cos)), c)[0]
    z.square().sum().backward()
    err = (z.detach() - ref.split(lengths, dim=1)[rank]).abs().max()
    dist.all_reduce(err, op=dist.ReduceOp.MAX)
    actual = torch.cat([v.grad.flatten() for module in [gdn, att] for v in module.parameters()])
    dist.all_reduce(actual)
    if rank == 0:
        print(
            json.dumps(
                dict(
                    cp=P,
                    tokens=sum(lengths),
                    value_heads=32,
                    key_heads=16,
                    max_hidden_error=err.item(),
                    max_grad_error=(actual - grads).abs().max().item(),
                )
            ),
            flush=True,
        )
    torch.testing.assert_close(actual, grads, atol=2e-4, rtol=1e-3)
    assert err < 1e-4
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(3)
    config = Qwen3_5TextConfig(
        hidden_size=32,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=8,
    )
    config._attn_implementation = "sdpa"
    gdn = Qwen3_5GatedDeltaNet(config, 0)
    att = Qwen3_5Attention(config, 1)
    step = torch.repeat_interleave(torch.arange(P), torch.tensor([4 + i % 3 for i in range(P)]))
    x = torch.randn(1, len(step), 32)
    cos = torch.ones(1, len(step), 4)
    mask = ((step[:, None] == step[None, :]) | (step[None, :] % 7 == 0)).tril()[None, None]
    z = att(gdn(x), position_embeddings=(cos, torch.zeros_like(cos)), attention_mask=mask)[0]
    z.square().sum().backward()
    grads = torch.cat([v.grad.flatten() for module in [gdn, att] for v in module.parameters()])
    gdn.zero_grad(set_to_none=True)
    att.zero_grad(set_to_none=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        mp.start_processes(worker, args=(tmp + "/store", gdn, att, x, z.detach(), grads), nprocs=P, start_method="fork")
