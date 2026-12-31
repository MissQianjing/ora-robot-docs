"""Independent, action-only LoRA baseline. The released backbone and FSQ stay frozen."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from ora.models.base_adapter import FMVLAAdapter

from .reference import CKPT, SAMPLE, Policy, append_turn, as_inputs, load_model, read_sample


class ActionLoRA(nn.Module):
    """Rank-r additive update on the action rows of the shared output projection."""

    def __init__(self, rank):
        super().__init__()
        self.down = nn.Linear(4096, rank, bias=False)
        self.up = nn.Linear(rank, 4096, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h):
        return self.up(self.down(h.float()))


def attach(model, path, offset):
    weights = load_file(path)
    update = ActionLoRA(weights["down.weight"].shape[0])
    update.load_state_dict(weights, strict=True)
    update.requires_grad_(False).eval()

    def hook(module, inputs, output):
        out = output.float()
        out[..., offset : offset + 4096] += update(inputs[0])
        return out

    return model.lm_head.register_forward_hook(hook)


def label_codes(policy, chunk):
    x = np.asarray(chunk, np.float32)
    if x.shape != (5, 20) or not np.isfinite(x).all():
        raise ValueError("expected a finite (5,20) array of measured-anchor relative targets")
    if np.any((x[:, [9, 19]] < 0) | (x[:, [9, 19]] > 1)):
        raise ValueError("canonical gripper commands must lie in [0,1]")
    norm = FMVLAAdapter._normalize(x, policy.adapter.cfg.action_norm_type, policy.stats.action)
    return policy.codec.encode(norm)


@torch.no_grad()
def features(model, policy, record, directory):
    obs, prompt = read_sample(directory)
    ids = label_codes(policy, record["actions"])
    prefix = as_inputs(policy.encoder.prepare(obs, prompt=record.get("prompt", prompt)))
    # A provided assistant reply is fixed conditioning, never a supervised target.
    if "reply" in record:
        suffix = policy.tok.encode(
            "<think>\n\n</think>\n\n" + record["reply"] + "<|im_end|>\n", add_special_tokens=False
        )
        prefix = append_turn(prefix, suffix, policy.encoder.prepare(obs, prompt=None))
    base = policy.protocol.text_vocabulary_size
    prev = torch.tensor([[base + i for i in ids[:-1]]])
    prefix["input_ids"] = torch.cat((prefix["input_ids"], prev), 1)
    prefix["mm_token_type_ids"] = torch.cat((prefix["mm_token_type_ids"], torch.zeros_like(prev)), 1)
    # The last prompt token predicts slot zero. Never condition a slot on its own label.
    h = model.model(**prefix, use_cache=False).last_hidden_state[0, -5:].clone()
    rows = [*policy.protocol.action_schedule[0], policy.protocol.think_token_id, policy.protocol.done_token_id]
    scores = F.linear(h, model.lm_head.weight[rows]).float()
    scores[1:, -2:] = -torch.inf
    return h.float(), scores, torch.tensor(ids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl", type=Path)
    src.add_argument("--smoke", action="store_true", help="one synthetic hold label, no demonstration data")
    p.add_argument("--output", type=Path, default=Path(".cache/fit"))
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.002)
    args = p.parse_args()
    if args.steps < 1 or args.rank < 1 or args.lr <= 0:
        p.error("positive steps, rank and learning rate required")
    torch.manual_seed(0)
    policy = Policy(CKPT)
    model, _ = load_model(CKPT)
    if args.smoke:
        hold = np.tile(policy.stats.action["offset"], (5, 1))
        hold[:, [9, 19]] = read_sample(SAMPLE)[0].state[[9, 19]]
        examples = [(dict(prompt="Hold both arms still.", reply="I will hold both arms still.", actions=hold), SAMPLE)]
    else:
        records = [json.loads(line) for line in args.jsonl.read_text().splitlines() if line.strip()]
        examples = [(r, args.jsonl.parent / r["sample"]) for r in records]
    if not examples:
        raise ValueError("empty training set")
    data = [features(model, policy, r, directory) for r, directory in examples]
    update = ActionLoRA(args.rank)
    optimizer = torch.optim.AdamW(update.parameters(), lr=args.lr)

    def loss_fn(batch):
        h, scores, labels = batch
        return F.cross_entropy(scores + F.pad(update(h), (0, 2)), labels)

    def mean_loss():
        with torch.no_grad():
            return torch.stack([loss_fn(x) for x in data]).mean().item()

    before = mean_loss()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(data[step % len(data)])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(update.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    after = mean_loss()
    if not np.isfinite(after) or (args.smoke and after >= before):
        raise RuntimeError("fit check failed")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "action_lora.safetensors"
    save_file(update.state_dict(), path)
    # Reload through the inference hook and compare all 4096 adjusted rows on the saved features.
    h = data[0][0].bfloat16()
    base = policy.protocol.text_vocabulary_size
    with torch.no_grad():
        expected = model.lm_head(h).float()
        expected[:, base : base + 4096] += update(h)
        handle = attach(model, path, base)
        torch.testing.assert_close(model.lm_head(h), expected, rtol=0, atol=0)
        handle.remove()
    report = dict(
        synthetic_hold=args.smoke,
        examples=len(data),
        rank=args.rank,
        steps=args.steps,
        learning_rate=args.lr,
        trainable_parameters=sum(v.numel() for v in update.parameters()),
        train_ce_before=before,
        train_ce_after=after,
        reload_matches=True,
    )
    print(report)
    (args.output / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
