"""Small, independent loss references. No distributed trainer or rollout scheduler."""

import torch


def token_log_probs(logits, ids, protocol, *, forced_opening=False):
    """Score one unpadded turn on the allowed support (unit temperature, no top-k).

    logits[t] predicts ids[t]. Forced context (including the trailing stop of an action)
    has log probability zero and is excluded from the policy loss. Do not include the newline.
    """
    if logits.ndim != 2 or logits.shape != (len(ids), protocol.vocabulary_size) or not ids:
        raise ValueError("expected one full vocabulary row per generated token")
    values, sampled = [], []
    for i, token in enumerate(ids):
        decision = protocol.decision(ids[:i])
        support = decision.allowed_token_ids
        if i == 0 and forced_opening:
            support = (protocol.think_token_id,)
        if token not in support:
            raise ValueError(f"token outside protocol at position {i}")
        selected = logits[i].float()
        normalizer = torch.logsumexp(selected[list(support)], dim=0)
        values.append(selected[token] - normalizer)
        sampled.append(len(support) > 1)
    return torch.stack(values), torch.tensor(sampled, device=logits.device)


def dr_grpo(logp, behavior_logp, sampled, reward, *, max_tokens, kl, lag, clip=0.2):
    """A group of trajectories with the same task and initial conditions.

    Fixed normalization by group size times a configured token budget. The caller must
    supply the policy lag and an independently computed KL for the acceptance check.
    """
    if logp.ndim != 2 or behavior_logp.shape != logp.shape or sampled.shape != logp.shape:
        raise ValueError("expected (group,tokens) arrays")
    if sampled.dtype != torch.bool or not sampled.any(1).all():
        raise ValueError("each trajectory needs at least one sampled token")
    if not 0 <= kl < 0.01 or lag not in (0, 1):
        raise ValueError("rollout outside KL or lag threshold")
    n, length = logp.shape
    if n < 2 or max_tokens < length or reward.shape != (n,) or not ((reward == 0) | (reward == 1)).all():
        raise ValueError("invalid group, binary reward or token budget")
    advantage = reward.detach().float()
    advantage = (advantage - advantage.mean())[:, None].expand_as(logp)[sampled]
    ratio = (logp[sampled].float() - behavior_logp.detach()[sampled].float()).exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("invalid importance ratio")
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).sum() / (n * max_tokens)
