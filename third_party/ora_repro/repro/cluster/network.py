"""Loss lives inside FSDP root: ranks can have different numbers of supervised rows."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .context import install


def sampled(p, s, i):
    support = p.protocol.decision(s.ids[:i]).allowed_token_ids
    if s.forced and i == 0:
        support = (p.protocol.think_token_id,)
    if s.ids[i] not in support:
        raise ValueError("invalid trajectory token")
    return support if len(support) > 1 else None


class Network(torch.nn.Module):
    def __init__(self, m, p, rl):
        super().__init__()
        self.policy = m
        self.p = p
        install(m)
        if rl:
            m.model.visual.requires_grad_(False)
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def project(self, x, y, support=None):
        logits = self.policy.lm_head(x).float()
        if support is None:
            return F.cross_entropy(logits, y, reduction="sum")
        return logits.gather(1, y[:, None])[:, 0] - logits.index_select(1, support).logsumexp(-1)

    def forward(self, batch, behavior=None, adv=0.0):
        x, local, targets, start, real = batch
        if "pixel_values" in x:
            x["pixel_values"] = x["pixel_values"].to(self.policy.model.visual.dtype)
        if int(x["position_ids"].max()) >= self.policy.config.text_config.max_position_embeddings:
            raise ValueError("MRoPE position overflow")
        h = self.policy.model(**x, use_cache=False).last_hidden_state[0]
        loss = h[0, 0].float() * 0
        kl = loss.detach().double()
        n = 0
        for j, (s, t) in enumerate(zip(local, targets, strict=True)):
            if start + j >= real or not s.supervise or s.masked:
                continue
            labels = torch.tensor(s.ids, device=h.device)
            if behavior is None:
                for u, y in zip(h[t].split(64), labels.split(64), strict=True):
                    loss = loss + checkpoint(self.project, u, y, use_reentrant=False)
                n += len(labels)
                continue
            values = []
            for i in range(len(labels)):
                ids = sampled(self.p, s, i)
                if ids is None:
                    continue
                support = torch.as_tensor(ids, device=h.device)
                values.append(
                    checkpoint(self.project, h[t[i : i + 1]], labels[i : i + 1], support, use_reentrant=False)
                )
            if not values:
                continue
            old = behavior[start + j].to(h.device)
            logp = torch.cat(values)
            if old.shape != logp.shape:
                raise ValueError("logp alignment")
            d = logp - old
            diff = -d.detach().double()
            kl = kl + (diff.expm1() - diff).sum()
            n += len(d)
            ratio = d.exp()
            loss = loss - torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum()
        # FSDP2 must reduce the same parameters on label-free/context-only shards.
        if not n:
            loss = loss + self.policy.lm_head.weight[0, 0].float() * 0
        if "pixel_values" not in x:
            for v in self.policy.model.visual.parameters():
                if v.requires_grad:
                    loss = loss + v.flatten()[0].float() * 0
        return loss, torch.stack((loss.detach().double(), kl, kl.new_tensor(n)))


def shard(net, device):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh(device, (torch.distributed.get_world_size(),))
    opts = dict(
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        ),
    )
    for layer in net.policy.model.language_model.layers:
        fully_shard(layer, **opts)
    # Group both embeddings, the vision encoder and final norm under the
    # root. No conditional per-camera or per-token collective.
    fully_shard(net, **opts)
