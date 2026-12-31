"""Synchronous on-policy sampler. Cached generation and independent parallel replay."""

import json
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from ora.inference.streaming.backend import StreamingObservation
from ora.playground.stations.abc_da import DaAbcStation
from ora.robot.protocol import decode_jpeg_rgb
from ora.sim.abc.tasks.reasoning_pnp.suites import EVAL_SUITES, suite_names
from repro.reference import SAMPLE, as_inputs, read_sample
from repro.rollout import jpeg

from .data import Step, forward


def tasks():
    abc = json.loads(Path("ora/playground/suites/abc_crank.json").read_text())["tasks"]
    names = abc + sorted(set().union(*(suite_names(s) for s in EVAL_SUITES)))
    if len(set(names)) != 104:
        raise ValueError("task catalogue changed")
    return names


@torch.no_grad()
def sample(m, p, a, task, seed, generator):
    proto = p.protocol
    station = None if a.bandit else DaAbcStation(task, seed, "abc_crank", view=False, sim_clock="lockstep")
    cache = None
    cursor = 0
    steps, old = [], []
    count = 0
    reason = "turn_limit"
    try:
        if station:
            cap = station.capture(jpeg=jpeg)
        for t in range(a.turns):
            if station:
                images = tuple(decode_jpeg_rgb(buf, (450, 600, 3)) for buf in cap["jpegs"])
                obs = StreamingObservation(t, 0, 60000, images, cap["state"])
                prompt = station.prompt
            else:
                obs, prompt = read_sample(SAMPLE)
            x = as_inputs(p.encoder.prepare(obs, prompt=prompt if not t else None))
            inputs = {k: v.to(m.device) for k, v in x.items()}
            inputs["pixel_values"] = inputs["pixel_values"].to(m.model.visual.dtype)
            pos, _ = m.model.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"], inputs["image_grid_thw"])
            base = 0 if cache is None else cache.get_seq_length()
            out = m(**inputs, position_ids=pos + cursor, past_key_values=cache, use_cache=True, logits_to_keep=1)
            start = cursor + int(pos.max()) + 1
            ids = []
            forced = not t and a.force_opening

            def advance(prev, token, index):
                return m(
                    input_ids=torch.tensor([[token]], device=m.device),
                    position_ids=torch.tensor([[index]], device=m.device),
                    past_key_values=prev.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )

            for j in range(a.tokens):
                support = (proto.think_token_id,) if forced and not j else proto.decision(ids).allowed_token_ids
                if len(support) == 1:
                    tok = support[0]
                else:
                    logits = out.logits[0, -1, list(support)].float()
                    k = int(torch.multinomial(logits.softmax(-1), 1, generator=generator))
                    old.append(logits[k] - logits.logsumexp(0))
                    tok = support[k]
                ids.append(tok)
                if tok in (proto.stop_token_id, proto.done_token_id):
                    break
                out = advance(out, tok, start + j)
            action = ids[0] in proto.action_schedule[0]
            steps.append(Step(x, ids, action, forced=forced))
            if not station:
                return steps, torch.stack(old), int(action and ids[0] % 2 == 0), "bandit"
            if ids[-1] == proto.done_token_id:
                reason = "done"
                break
            if ids[-1] != proto.stop_token_id:
                reason = "text_limit"
                break
            if action:
                count += 1
                more = count < a.chunks and t + 1 < a.turns
                job = station.submit(p.decoder.decode(ids[:-1]), lookahead=more)
                if not more:
                    station.drain()
                    job.done.result(timeout=90)
                    reason = "chunk_limit" if count == a.chunks else "turn_limit"
                    break
                cap = station.capture_started(job, jpeg).result(timeout=90)
            out = advance(out, ids[-1], start + len(ids) - 1)
            cache = advance(out, p.newline, start + len(ids)).past_key_values
            if action:
                for layer, mode in zip(cache.layers, m.config.text_config.layer_types, strict=True):
                    if mode == "full_attention":
                        layer.crop(base - layer.get_seq_length())
                        assert layer.get_seq_length() == base
            else:
                cursor = start + len(ids) + 1
        station.drain()
        if count:
            job.done.result(timeout=90)
        reward = int(station.env.evaluate_task().to_info(squeeze=True)["success"])
        return steps, torch.stack(old), reward, reason
    finally:
        if station:
            station.close()


def score(m, p, a, steps):
    hs = forward(m, p, steps, a.budget, a.flex)
    result = []

    # Chunk the projection and recompute it in backward. A text turn can
    # otherwise retain hundreds of full 252175-way softmaxes per trajectory.
    def logp(x, choices, targets):
        logits = m.lm_head(x).float()
        denom = logits.index_select(1, choices).logsumexp(1)
        return logits.gather(1, targets[:, None])[:, 0] - denom

    for h, s in zip(hs, steps, strict=True):
        groups = {}
        for i, tok in enumerate(s.ids):
            decision = p.protocol.decision(s.ids[:i])
            support = decision.allowed_token_ids
            if tok not in support or (not i and s.forced and tok != p.protocol.think_token_id):
                raise ValueError("invalid rollout")
            if len(support) > 1 and (i or not s.forced):
                groups.setdefault(decision.kind, (support, []))[1].append(i)
        for support, indices in groups.values():
            choices = torch.tensor(support, device=h.device)
            for start in range(0, len(indices), 64):
                positions = indices[start : start + 64]
                targets = torch.tensor([s.ids[k] for k in positions], device=h.device)
                result.append(checkpoint(logp, h[positions], choices, targets, use_reentrant=False))
    return torch.cat(result)


def gate(new, old, lag):
    d = torch.cat([x - y for x, y in zip(old, new, strict=True)]).double()
    kl = (d.expm1() - d).mean().item()
    return lag in (0, 1) and 0 <= kl < 0.01, kl, d.abs().max().item()


def update(m, p, a, opt, task, seed):
    m.eval()
    generator = torch.Generator(device=m.device).manual_seed(seed)
    group = [sample(m, p, a, task, seed, generator) for _ in range(a.group)]
    docs, old, rewards, ends = zip(*group)
    with torch.no_grad():
        new = [score(m, p, a, d) for d in docs]
        accepted, kl, error = gate(new, old, 0)
    stats = dict(
        task=task,
        seed=seed,
        rewards=rewards,
        ends=ends,
        sampled=[len(x) for x in old],
        kl=kl,
        max_logp_error=error,
        lag=0,
        updated=False,
    )
    if not accepted or len(set(rewards)) == 1:
        return dict(stats, skip="gate" if not accepted else "constant_reward")
    # One optimizer step per group. Backpropagate one trajectory at a time.
    opt.zero_grad(set_to_none=True)
    mean = sum(rewards) / a.group
    loss = 0.0
    for doc, b, r in zip(docs, old, rewards, strict=True):
        ratio = (score(m, p, a, doc) - b).exp()
        adv = r - mean
        term = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / (a.group * a.tokens * a.turns)
        term.backward()
        loss += term.item()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), float("inf"), error_if_nonfinite=True)
    opt.step()
    stats.update(updated=True, grad_norm=norm.item(), loss=loss)
    return stats
