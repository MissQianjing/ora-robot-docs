"""Turn-aligned context sharding. All activation collectives have an autograd inverse."""

import copy
from dataclasses import dataclass
from types import MethodType

import torch
from torch import distributed as dist
from torch.distributed.nn.functional import all_to_all_single
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from repro.training.data import layout


def exchange(x, send, recv, group):
    if len(send) == 1:
        return x
    if x.is_cuda:
        from megatron.core.tensor_parallel.mappings import all_to_all

        return all_to_all(group, x.contiguous(), recv, send)
    y = x.new_empty((sum(recv), *x.shape[1:]))
    return all_to_all_single(y, x.contiguous(), output_split_sizes=recv, input_split_sizes=send, group=group)


@dataclass
class Context:
    group: object
    lengths: list
    retained: list
    turns: list
    rank: int

    def prior(self, x):
        # Gather only persistent KV. Include one dummy row per sender, even for
        # action-only shards, so every rank participates in the backward.
        keep = [v for v, (_, save) in zip(x.split([n for n, _ in self.turns]), self.turns, strict=True) if save]
        local = torch.cat([x[:1], *keep])
        recv = [n + 1 for n in self.retained]
        shared = exchange(local.repeat(len(recv), 1, 1), [len(local)] * len(recv), recv, self.group)
        rows = shared.split(recv)
        return torch.cat([shared[:0], *[r[1:] for r in rows[: self.rank]]])

    def transpose(self, x, inverse=False):
        # [local tokens, P, width] <-> [global tokens, width] for one owner.
        p = len(self.lengths)
        n = self.lengths[self.rank]
        if inverse:
            out = exchange(x, self.lengths, [n] * p, self.group)
            return out.view(p, n, -1).transpose(0, 1).contiguous()
        return exchange(x.transpose(0, 1).reshape(p * n, -1), [n] * p, self.lengths, self.group)


def attention(self, hidden_states, position_embeddings, attention_mask, **kwargs):
    c = attention_mask
    n = hidden_states.size(1)
    shape = (1, n, -1, self.head_dim)
    q, gate = self.q_proj(hidden_states).view(1, n, -1, 2 * self.head_dim).chunk(2, -1)
    q = self.q_norm(q).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    v = self.v_proj(hidden_states).view(shape)
    kv = torch.cat((k.transpose(1, 2), v), -1)[0]
    past = c.prior(kv)
    outputs = []
    pos = 0
    for length, save in c.turns:
        end = pos + length
        keys = torch.cat((past, kv[pos:end]))
        key, val = keys.transpose(0, 1).unsqueeze(0).chunk(2, -1)
        # Bottom-right causal triangle: all past tokens, then this turn's prefix.
        from torch.nn.attention.bias import causal_lower_right

        out = F.scaled_dot_product_attention(
            q[:, :, pos:end],
            key,
            val,
            attn_mask=causal_lower_right(length, len(keys)),
            scale=self.scaling,
            enable_gqa=True,
        )
        outputs.append(out)
        if save:
            past = keys
        pos = end
    o = torch.cat(outputs, 2).transpose(1, 2).reshape(1, n, -1)
    return self.o_proj(o * gate.reshape(1, n, -1).sigmoid()), None


def delta(self, hidden_states, attention_mask, **kwargs):
    c = attention_mask
    p = len(c.lengths)
    n = hidden_states.size(1)
    h = self.num_v_heads
    dk, dv = self.head_k_dim, self.head_v_dim
    x = self.in_proj_qkv(hidden_states)[0]
    # Convolution needs the previous shard's unfiltered tail.
    halo = self.conv_kernel_size - 1
    if min(c.lengths) < halo:
        raise ValueError("turn shorter than convolution halo")
    if p > 1 and halo:
        tails = exchange(x[-halo:].repeat(p, 1), [halo] * p, [halo] * p, c.group)
        left = tails[(c.rank - 1) * halo : c.rank * halo] if c.rank else tails[:0]
        x = torch.cat([left, x])
    mixed = F.silu(self.conv1d(x.T[None])[:, :, : len(x)])[:, :, -n:].transpose(1, 2)[0]
    q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], -1)
    # At CP=64 there are only 32 V heads. The delta rule is column-separable
    # in V, so split V channels while duplicating q,k,beta,g, never the state history.
    split = max(1, p // h)
    if h * split % p or dv % split:
        raise ValueError("CP must divide V heads or split each V head evenly")
    heads = h * split // p

    def expand(t):
        return t.view(n, -1, dk).repeat_interleave(h * split // self.num_k_heads, dim=1)

    width = dv // split
    qkv = torch.cat((expand(q), expand(k), v.reshape(n, h * split, width)), -1)
    blocks = c.transpose(qkv.reshape(n, p, -1)).view(1, -1, heads, 2 * dk + width)
    q, k, v = blocks.split([dk, dk, width], -1)
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
    beta = self.in_proj_b(hidden_states).sigmoid()
    gb = torch.stack((g, beta.float()), -1).repeat_interleave(split, dim=2)
    g, b = c.transpose(gb.reshape(n, p, -1)).view(1, -1, heads, 2).unbind(-1)
    y, _ = self.chunk_gated_delta_rule(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g=g.contiguous(),
        beta=b.to(beta.dtype).contiguous(),
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    y = c.transpose(y.reshape(sum(c.lengths), -1), True).view(-1, dv)
    z = self.in_proj_z(hidden_states).reshape(-1, dv)
    return self.out_proj(self.norm(y, z).reshape(1, n, -1))


def install(model):
    for layer in model.model.language_model.layers:
        if layer.block_type == "linear_attention":
            layer.linear_attn.forward = MethodType(delta, layer.linear_attn)
        else:
            layer.self_attn.forward = MethodType(attention, layer.self_attn)


def partition(doc, policy, group, device, limit):
    p, r = dist.get_world_size(group), dist.get_rank(group)
    # Dummy turns are strictly after all real queries. No artificial targets.
    doc = list(doc)
    real = len(doc)
    if sum(s.inputs["input_ids"].numel() + len(s.ids) + 1 for s in doc) > limit:
        raise ValueError("document exceeds token budget")
    while len(doc) < p:
        dummy = copy.copy(doc[-1])
        dummy.supervise = False
        dummy.action = True
        doc.append(dummy)
    bounds = [len(doc) * i // p for i in range(p + 1)]

    def size(s):
        return s.inputs["input_ids"].numel() + len(s.ids) + 1

    chunks = [doc[a:b] for a, b in zip(bounds, bounds[1:])]
    lengths = [sum(map(size, d)) for d in chunks]
    retained = [sum(size(s) for s in d if not s.action) for d in chunks]
    local = chunks[r]
    x, targets, _, _ = layout(local, policy)
    spans = []
    offset = 0
    for s in local:
        n = size(s)
        if not s.action:
            spans.append(int(x["position_ids"][:, :, offset : offset + n].max()) + 1)
        offset += n
    width = torch.zeros(p, dtype=torch.long, device=device)
    width[r] = max(spans, default=0)
    dist.all_reduce(width, group=group)
    x = {k: v.to(device) for k, v in x.items()}
    x["position_ids"] += width[:r].sum()
    context = Context(group, lengths, retained, [(size(s), not s.action) for s in local], r)
    x["attention_mask"] = {"full_attention": context, "linear_attention": context}
    return x, local, targets, bounds[r], real
