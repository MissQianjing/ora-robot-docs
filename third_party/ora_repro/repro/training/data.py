"""Episode lowering shared by mid-training, sampling and policy scoring."""

import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from ora.models.qwen3_5.eviction import Segment, gapped_turn_starts, token_step_preserved
from ora.models.qwen3_5.mrope import compute_mrope_positions
from ora.utils.math_utils import rot6d_to_rotmat, rotmat_to_rot6d
from repro.fit import label_codes
from repro.reference import as_inputs, read_sample


@dataclass
class Step:
    inputs: dict
    ids: list
    action: bool
    supervise: bool = True
    forced: bool = False
    masked: bool = False


def relative(anchor, targets):
    """Invert ora/robot/controllers.py: R_target = R_delta @ R_anchor."""
    anchor, targets = np.asarray(anchor), np.asarray(targets)
    if anchor.shape != (20,) or targets.shape != (5, 20):
        raise ValueError("expected one anchor and five absolute targets")
    out = targets.astype(np.float32, copy=True)
    for i in (0, 10):
        out[:, i : i + 3] -= anchor[i : i + 3]
        r = slice(i + 3, i + 9)
        out[:, r] = rotmat_to_rot6d(rot6d_to_rotmat(targets[:, r]) @ rot6d_to_rotmat(anchor[r]).T)
    return out


def vl_input(policy, root, row):
    images = [Image.open(root / f).convert("RGB") for f in row.get("images", [])]
    parts = [{"type": "image"} for _ in images] + [{"type": "text", "text": row["prompt"]}]
    text = policy.tok.apply_chat_template(
        [dict(role="user", content=parts)],
        tokenize=False,
        add_generation_prompt=True,
        is_action_generation=True,
        chat_template=policy.adapter.cfg.get_chat_template(),
    )
    batch = policy.adapter.processor(
        text=[text], images=images or None, return_tensors="pt", return_mm_token_type_ids=True
    )
    ids = batch.input_ids
    out = dict(input_ids=ids, mm_token_type_ids=batch.get("mm_token_type_ids", torch.zeros_like(ids)))
    if images:
        from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels

        out.update(
            image_grid_thw=batch.image_grid_thw,
            pixel_values=normalize_uint8_pixels(batch.pixel_values, torch.bfloat16, *policy.adapter._image_stats),
        )
    return out


def mask_history(steps, rng, fraction=0.1):
    # Expected coverage 10% on long runs: mean span 4, expected gap 36.
    if not 0 <= fraction <= 1:
        raise ValueError("invalid masking rate")
    remaining = 0
    for i, step in enumerate(steps):
        step.masked = False
        if not step.action or not step.supervise:
            remaining = 0
            continue
        if not remaining and rng.random() < fraction / (4 - 3 * fraction):
            n = 0
            for candidate in steps[i : i + 6]:
                if not candidate.action or not candidate.supervise:
                    break
                n += 1
            if n >= 2:
                remaining = rng.randint(2, n)
        step.masked = remaining > 0
        remaining = max(0, remaining - 1)


def episode(policy, root, record, seed, fraction=0.1):
    steps = []
    p = policy.protocol
    for i, row in enumerate(record["turns"]):
        if sum(k in row for k in ("actions", "absolute", "answer", "done")) != 1:
            raise ValueError("one target type per turn required")
        if "sample" in row:
            obs, default = read_sample(root / row["sample"])
            prompt = row.get("prompt", default if i == 0 else None)
            x = as_inputs(policy.encoder.prepare(obs, prompt=prompt))
        else:
            if "answer" not in row:
                raise ValueError("robot actions need a measured observation")
            x = vl_input(policy, root, row)
        action = "actions" in row or "absolute" in row
        if action:
            chunk = row["actions"] if "actions" in row else relative(obs.state, row["absolute"])
            ids = [p.text_vocabulary_size + k for k in label_codes(policy, chunk)] + [p.stop_token_id]
        elif "done" in row:
            if row["done"] is not True or i != len(record["turns"]) - 1:
                raise ValueError("done must terminate an episode")
            ids = [p.done_token_id]
        else:
            text = "<think>\n" + row.get("reasoning", "").strip() + "\n</think>\n\n" + row["answer"].strip()
            ids = policy.tok.encode(text, add_special_tokens=False) + [p.stop_token_id]
        steps.append(Step(x, ids, action, supervise=row.get("loss", True)))
    if not steps:
        raise ValueError("empty episode")
    mask_history(steps, random.Random(seed), fraction)
    return steps


def layout(steps, policy):
    ids, positions, segments, spans, targets, pixels, grids = [], [], [], [], [], [], []
    for step in steps:
        x = step.inputs
        prompt = x["input_ids"][0].tolist()
        grid = x.get("image_grid_thw")
        if grid is not None:
            pixels.append(x["pixel_values"])
            grids.append(grid)
        pos = compute_mrope_positions(x["input_ids"][0], x["mm_token_type_ids"][0], grid, 2)
        width = int(pos.max()) + 1
        start = len(ids)
        ids.extend(prompt)
        # Mask the entire span and exclude its labels: never teach mask generation.
        body = step.ids.copy()
        if step.masked:
            body[:5] = [policy.tok.convert_tokens_to_ids("<|action_mask|>")] * 5
        targets.append(torch.arange(len(ids) - 1, len(ids) - 1 + len(body)))
        ids.extend(body + [policy.newline])
        positions.append(torch.cat([pos, torch.arange(width, width + len(body) + 1).expand(3, -1)], 1))
        spans.append(width + len(body) + 1)
        segments.append(Segment(start, len(ids), True, step.action))
    # The last turn has no future queries. Keeping it is equivalent for causal attention,
    # and allows action-only trajectories in the upstream layout validator.
    if all(s.evicted for s in segments):
        last = segments[-1]
        segments[-1] = Segment(last.start, last.end, True, False)
    starts = gapped_turn_starts(segments, spans)
    pos = torch.cat([p + s for p, s in zip(positions, starts, strict=True)], 1)
    step, keep = map(torch.tensor, token_step_preserved(segments))
    inputs = dict(input_ids=torch.tensor([ids]), position_ids=pos[:, None, :])
    if pixels:
        inputs.update(pixel_values=torch.cat(pixels), image_grid_thw=torch.cat(grids))
    return inputs, targets, step, keep


def dense_mask(step, keep):
    return (keep[None, :] | (step[:, None] == step[None, :])).tril()[None, None]


def forward(model, policy, steps, limit, flex=False):
    x, targets, step, keep = layout(steps, policy)
    size = step.numel()
    if size > limit or int(x["position_ids"].max()) >= model.config.text_config.max_position_embeddings:
        raise ValueError(f"episode exceeds budget ({size} tokens); no truncation")
    device = model.device
    x = {k: v.to(device) for k, v in x.items()}
    if "pixel_values" in x:
        x["pixel_values"] = x["pixel_values"].to(model.model.visual.dtype)
    if flex:
        from torch.nn.attention.flex_attention import create_block_mask

        step, keep = step.to(device), keep.to(device)

        def visible(b, h, q, k):
            return (q >= k) & (keep[k % size] | (step[q % size] == step[k % size]))

        mask = create_block_mask(visible, None, None, size, size, device=str(device), _compile=True)
    else:
        if size > 16384:
            raise ValueError("dense CPU/reference mask too large, enable CUDA FlexAttention")
        mask = dense_mask(step, keep).to(device)
    hidden = model.model(
        **x, attention_mask={"full_attention": mask, "linear_attention": None}, use_cache=False
    ).last_hidden_state[0]
    return [hidden[t.to(device)] for t in targets]


def packs(documents, budget):
    """Logical packing. Independent forwards reset recurrent state at every document."""
    batch = []
    n = 0
    for doc in documents:
        size = sum(s.inputs["input_ids"].numel() + len(s.ids) + 1 for s in doc)
        if size > budget:
            raise ValueError(f"whole document needs {size} tokens")
        if n + size > budget:
            yield batch
            batch, n = [], 0
        n += size
        batch.append(doc)
    if batch:
        yield batch
