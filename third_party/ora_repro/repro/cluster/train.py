"""torchrun entry. Megatron-Core CP/DP mesh; FSDP2 parameters; global token normalization."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)

from repro.reference import CKPT, Policy
from repro.training.data import episode
from repro.training.model import build

from .context import partition
from .documents import Documents
from .network import Network, shard
from .runtime import start, stop


def log(**row):
    if dist.get_rank() == 0:
        print(json.dumps(row, allow_nan=False), flush=True)


def save(net, opt, out, meta):
    path = out / f"step-{meta['step']:06d}-attempt-{meta['attempt']:06d}"
    if path.exists():
        raise FileExistsError(path)
    dist.barrier()
    model, optimizer = get_state_dict(net, opt)
    dcp.save({"model": model, "opt": optimizer}, checkpoint_id=path)
    dist.barrier()
    if not dist.get_rank():
        tmp = path / "meta.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(path / "ready.json")
    dist.barrier()
    log(checkpoint=str(path))


def restore(net, opt, path, meta, transfer):
    saved = json.loads((path / "ready.json").read_text())
    if transfer:
        if saved["stage"] != "mid" or saved["init"] != meta["init"] or not saved["step"]:
            raise ValueError("expected a trained mid checkpoint")
        model = get_model_state_dict(net)
        dcp.load({"model": model}, checkpoint_id=path)
        set_model_state_dict(net, model)
    else:
        if any(saved[k] != v for k, v in meta.items() if k not in ("step", "attempt")):
            raise ValueError("incompatible resume")
        model, optimizer = get_state_dict(net, opt)
        dcp.load({"model": model, "opt": optimizer}, checkpoint_id=path)
        set_state_dict(net, opt, model_state_dict=model, optim_state_dict=optimizer)
        meta.update(saved)


def optimize(net, opt, records, group, a, p, device, scale, backward):
    total = torch.zeros(3, device=device, dtype=torch.float64)
    for doc, old, adv in records:
        batch = partition(doc, p, group, device, a.budget)
        with torch.set_grad_enabled(backward):
            loss, stats = net(batch, old, adv)
            total += stats
            if backward:
                (loss * scale).backward()
    dist.all_reduce(total)
    return total.tolist()


def main(a):
    torch.set_num_threads(a.threads)
    cp, dp, device = start(a.cp)
    rank = dist.get_rank(dp)
    width = dist.get_world_size(dp)
    world = dist.get_world_size()
    rl = a.stage == "rl"
    if rl and (not (a.mid or a.resume) or a.group % width or a.group < 2):
        raise ValueError("RL requires a checkpoint and a group divisible by DP size")
    if not rl and (not a.data or a.mid):
        raise ValueError("mid requires --data")
    if min(a.steps, a.accum, a.save_every, a.attempts, a.turns, a.chunks) < 1 or a.tokens < 6:
        raise ValueError("bad training limits")
    if not rl:
        rows = Documents(a.data, a.seed)
    meta = dict(
        stage=a.stage,
        init=a.init,
        cp=a.cp,
        dp=width,
        seed=a.seed,
        lr=a.lr,
        accum=a.accum,
        data=None if rl else rows.sha,
        group=a.group,
        tokens=a.tokens,
        turns=a.turns,
        chunks=a.chunks,
        backend=a.backend,
        task=a.task,
        step=0,
        attempt=0,
    )
    torch.manual_seed(a.seed)
    p = Policy(CKPT)
    m = build(p, a.init, device)
    net = Network(m, p, rl)
    shard(net, device)
    opt = (torch.optim.Adam if rl else torch.optim.AdamW)(
        [v for v in net.parameters() if v.requires_grad], lr=a.lr, foreach=False
    )
    if a.resume or a.mid:
        restore(net, opt, a.resume or a.mid, meta, bool(a.mid))
    if rl and (a.out / "finished.json").exists():
        raise FileExistsError("use a fresh --out for resumed actors")
    log(config=meta, device=device)
    while meta["step"] < a.steps and meta["attempt"] < a.attempts:
        opt.zero_grad(set_to_none=True)
        i = meta["attempt"]
        if rl:
            from .rollout import collect

            records, rewards, lag = collect(a, p, net, meta, rank, width, device)
            _, kl, count = optimize(net, opt, records, cp, a, p, device, 1.0, False)
            kl = kl / count if count else float("inf")
            accept = 0 <= kl < 0.01 and lag in (0, 1) and len(set(rewards)) > 1
            log(attempt=i + 1, rewards=rewards, lag=lag, kl=kl, sampled=count, accepted=accept)
            denom = a.group * a.tokens * a.turns
        else:
            records = []
            for j in range(a.accum):
                index = (i * a.accum + j) * width + rank
                doc = episode(p, a.data.parent, json.loads(rows[index]), a.seed + index)
                records.append((doc, None, 0.0))
            labels = sum(len(s.ids) for d, _, _ in records for s in d if s.supervise and not s.masked)
            count = torch.tensor(labels, device=device)
            dist.all_reduce(count, group=dp)
            denom = count.item()
            accept = denom > 0
        meta["attempt"] += 1
        if accept:
            value, _, seen = optimize(net, opt, records, cp, a, p, device, world / denom, True)
            if not rl and seen != denom:
                raise ValueError("label count mismatch")
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), float("inf") if rl else 1.0, error_if_nonfinite=True
            )
            opt.step()
            meta["step"] += 1
            log(step=meta["step"], attempt=i + 1, loss=value / denom, grad_norm=norm.item(), labels=seen)
        if (accept and meta["step"] % a.save_every == 0) or meta["step"] == a.steps or meta["attempt"] == a.attempts:
            save(net, opt, a.out, meta)
    if rl and not dist.get_rank():
        (a.out / "finished.json").write_text(json.dumps(meta))
    if not rl:
        rows.stream.close()
    stop()
    if meta["step"] < a.steps:
        raise SystemExit("attempt limit reached before requested updates")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["mid", "rl"])
    ap.add_argument("--init", choices=["tiny", "qwen"], default="qwen")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--task")
    ap.add_argument("--backend", choices=["sglang", "bandit", "abc"], default="sglang")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--mid", type=Path)
    g.add_argument("--resume", type=Path)
    for k, v in dict(
        cp=64,
        steps=None,
        accum=1,
        seed=0,
        threads=2,
        budget=1499136,
        group=16,
        tokens=512,
        turns=72,
        chunks=64,
        save_every=10,
        attempts=2000,
        workers=1,
        timeout=3600,
    ).items():
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    ap.add_argument("--lr", type=float)
    a = ap.parse_args()
    if a.lr is None:
        a.lr = 2e-6 if a.stage == "rl" else 1e-5
    if a.steps is None:
        a.steps = 200 if a.stage == "rl" else 1
    main(a)
