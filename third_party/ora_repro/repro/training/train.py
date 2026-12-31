"""Reference mid-training and synchronous Dr. GRPO."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from repro.reference import CKPT, Policy

from .data import episode, forward, packs
from .model import build
from .online import tasks, update


def batches(a, p):
    epoch = 0
    rows = a.data.read_text().splitlines()
    if not rows:
        raise ValueError("empty dataset")
    while True:
        order = list(range(len(rows)))
        rng = random.Random(a.seed + epoch)
        rng.shuffle(order)
        docs = (episode(p, a.data.parent, json.loads(rows[i]), rng.getrandbits(64), a.mask) for i in order)
        yield from packs(docs, a.budget)
        epoch += 1


def mid(m, p, a, opt, batch):
    m.train()
    opt.zero_grad(set_to_none=True)
    n = sum(len(s.ids) for d in batch for s in d if s.supervise and not s.masked)
    if not n:
        return dict(updated=False, skip="no_labels")
    total = 0.0

    def ce(h, y):
        return torch.nn.functional.cross_entropy(m.lm_head(h).float(), y, reduction="sum")

    for d in batch:
        if not any(s.supervise and not s.masked for s in d):
            continue
        hs = forward(m, p, d, a.budget, a.flex)
        loss = 0
        for s, h in zip(d, hs, strict=True):
            if s.supervise and not s.masked:
                labels = torch.tensor(s.ids, device=m.device)
                for x, y in zip(h.split(64), labels.split(64), strict=True):
                    loss = loss + checkpoint(ce, x, y, use_reentrant=False) / n
        total += loss.item()
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    vision = torch.nn.utils.clip_grad_norm_(m.model.visual.parameters(), float("inf"))
    opt.step()
    return dict(
        updated=True,
        documents=len(batch),
        labels=n,
        loss=total,
        grad_norm=norm.item(),
        vision_grad_after_clip=vision.item(),
    )


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rl = a.stage == "rl"
    if rl and not (a.mid or a.resume):
        raise ValueError("RL needs --mid or --resume")
    if a.resume and a.mid:
        raise ValueError("choose one checkpoint")
    if a.out.exists() and not a.resume:
        raise FileExistsError(a.out)
    if a.flex and not a.device.startswith("cuda"):
        raise ValueError("FlexAttention requires CUDA here")
    if a.bandit and not rl:
        raise ValueError("bandit is an RL test only")
    a.lr = a.lr or (2e-6 if rl else 1e-5)
    a.steps = a.steps or (200 if rl else 1)
    if min(a.turns, a.chunks, a.steps, a.save_every, a.budget) < 1 or a.group < 2 or a.tokens < 6:
        raise ValueError("invalid limits")
    cfg = {
        k: str(v)
        for k, v in vars(a).items()
        if k not in ("resume", "mid", "out", "steps", "save_every", "max_attempts")
    }
    if not rl:
        cfg["data_sha256"] = hashlib.sha256(a.data.read_bytes()).hexdigest()
    state = (
        torch.load(a.resume or a.mid, map_location="cpu", weights_only=True, mmap=True) if a.resume or a.mid else None
    )
    if state and (
        state["config"]["init"] != a.init
        or (a.resume and state["config"] != cfg)
        or (a.mid and (state["config"]["stage"] != "mid" or not state["step"]))
    ):
        raise ValueError("wrong checkpoint stage, model or resume configuration")
    p = Policy(CKPT)
    m = build(p, a.init, a.device, a.flex)
    if state:
        m.load_state_dict(state["model"])
    if rl:
        m.model.visual.requires_grad_(False)
    elif a.device.startswith("cuda"):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [v for v in m.parameters() if v.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr, foreach=False) if rl else torch.optim.AdamW(params, lr=a.lr, foreach=False)
    step = attempt = 0
    if a.resume:
        step, attempt = state["step"], state["attempt"]
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if a.device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda_rng"], a.device)
    del state
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not rl:
        stream = batches(a, p)
        for _ in range(attempt):
            next(stream)
    print(json.dumps(dict(config=cfg, trainable=sum(v.numel() for v in params), start=step)), flush=True)
    while step < a.steps and attempt < a.max_attempts:
        seed = a.seed + attempt
        with torch.autocast("cuda", cache_enabled=False, dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
            if rl:
                task = "bandit" if a.bandit else a.task or random.Random(seed).choice(tasks())
                stats = update(m, p, a, opt, task, seed)
            else:
                stats = mid(m, p, a, opt, next(stream))
        attempt += 1
        step += int(stats["updated"])
        print(json.dumps(dict(attempt=attempt, step=step, **stats), allow_nan=False), flush=True)
        if (stats["updated"] and step % a.save_every == 0) or step == a.steps or attempt == a.max_attempts:
            tmp = a.out.with_suffix(".partial")
            torch.save(
                dict(
                    model=m.state_dict(),
                    optimizer=opt.state_dict(),
                    config=cfg,
                    step=step,
                    attempt=attempt,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None,
                ),
                tmp,
            )
            tmp.replace(a.out)
    if step < a.steps:
        raise SystemExit("attempt budget exhausted before requested updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["mid", "rl"])
    parser.add_argument("--init", choices=["tiny", "qwen"], default="qwen")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--mid", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--mask", type=float, default=0.1)
    for name, default in dict(
        group=16,
        seed=0,
        threads=4,
        turns=72,
        tokens=512,
        chunks=64,
        budget=1499136,
        steps=None,
        save_every=10,
        max_attempts=2000,
    ).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--flex", action="store_true")
    parser.add_argument("--bandit", action="store_true", help="synthetic parity test, no simulation")
    parser.add_argument("--force-opening", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.stage == "mid" and not args.data:
        parser.error("mid requires --data")
    run(args)
