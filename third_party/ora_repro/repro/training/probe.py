"""Memory-bounded CPU verification of one full 9B backward and the first AdamW update."""

import json
from pathlib import Path

import torch

from repro.reference import CKPT, Policy

from .data import episode, forward
from .model import build


def main():
    torch.set_num_threads(12)
    torch.manual_seed(0)
    p = Policy(CKPT)
    m = build(p, "qwen", "cpu", probe=True).train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    path = Path(__file__).with_name("demo.jsonl")
    d = episode(p, path.parent, json.loads(path.read_text().splitlines()[0]), 0)
    labels = torch.tensor([i for s in d for i in s.ids])

    def ce():
        h = torch.cat(forward(m, p, d, 16384))
        return torch.nn.functional.cross_entropy(m.lm_head(h).float(), labels)

    before = ce()
    print(json.dumps(dict(before=before.item(), labels=len(labels))), flush=True)
    before.backward()
    norms = {}
    for name, part in [("vision", m.model.visual), ("language", m.model.language_model), ("head", m.lm_head)]:
        norms[name] = (
            torch.stack([torch.linalg.vector_norm(v.grad, dtype=torch.float32) for v in part.parameters()])
            .norm()
            .item()
        )
    norm = sum(x * x for x in norms.values()) ** 0.5
    if not (0 < norm < float("inf")):
        raise ValueError(norm)
    print(json.dumps(norms), flush=True)
    # t=1 bias correction gives m_hat=g, v_hat=g^2. No moments saved for this isolated test.
    with torch.no_grad():
        for v in m.parameters():
            for w, g in zip(v.view(-1).split(1 << 21), v.grad.view(-1).split(1 << 21), strict=True):
                grad = g.float().mul_(min(1.0, 1 / (norm + 1e-6)))
                w.copy_(w.float().mul_(1 - 1e-5 * 0.01).addcdiv_(grad, grad.abs().add_(1e-8), value=-1e-5))
            v.grad = None
        print(json.dumps(dict(parameters=sum(v.numel() for v in m.parameters()), after=ce().item())), flush=True)


if __name__ == "__main__":
    main()
