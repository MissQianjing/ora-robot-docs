"""Versioned shared-filesystem transport for Miles samples, with separate simulator workers."""

import json
import random
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from miles.rollout.filter_hub.common_filters import apply_reward_nonzero_std_filter, group_staleness
from miles.rollout.reward_shaping import reward_group_segments
from miles.utils.types import Sample, WeightVersionSpan, WeightVersionsPerCall
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from repro.training.data import Step
from repro.training.model import build
from repro.training.online import sample, tasks

from .network import sampled


def write_sample(folder, job, j, p, trajectory):
    steps, lp, reward, reason = trajectory
    if reward not in (0, 1) or not torch.isfinite(lp).all():
        raise ValueError("invalid trajectory")
    mask = [int(sampled(p, s, i) is not None) for s in steps for i in range(len(s.ids))]
    if sum(mask) != len(lp) or not len(lp):
        raise ValueError("missing behavior LPs")
    ids = [tok for s in steps for tok in s.ids]
    values = torch.zeros(len(ids))
    values[torch.tensor(mask, dtype=torch.bool)] = lp.cpu()
    version = WeightVersionsPerCall(spans=[WeightVersionSpan(str(job["version"]), 0, len(ids))], output_start=0)
    sample = Sample(
        index=j,
        group_index=job["attempt"],
        tokens=ids,
        response_length=len(ids),
        rollout_log_probs=values.tolist(),
        loss_mask=mask,
        reward=reward,
        weight_versions=[version],
        status=Sample.Status.COMPLETED,
        metadata=dict(task=job["task"], seed=job["seed"], reason=reason),
    )
    # Compact Miles response axis. Observations and turn boundaries are sidecars.
    tmp = folder / f"{j}.partial"
    torch.save([asdict(s) for s in steps], tmp)
    tmp.replace(folder / f"{j}.pt")
    tmp.write_text(json.dumps(sample.to_dict(), allow_nan=False))
    tmp.replace(folder / f"{j}.json")


def load_group(folder, job, p, rank, width):
    samples = [Sample.from_dict(json.loads((folder / f"{j}.json").read_text())) for j in range(job["group"])]
    cfg = SimpleNamespace(reward_key=None, length_penalty_coeff=0.0)
    if reward_group_segments(cfg, samples) != [list(range(len(samples)))]:
        raise ValueError("mixed groups")
    lag = group_staleness(samples, job["version"])
    rewards = [s.reward for s in samples]
    if not all(r in (0, 1) for r in rewards):
        raise ValueError("expected binary outcomes")
    varying = bool(apply_reward_nonzero_std_filter(cfg, samples).keep)
    if varying != (len(set(rewards)) > 1):
        raise ValueError("invalid Miles group")
    records = []
    for j in range(rank, len(samples), width):
        s = samples[j]
        if (s.index, s.group_index, s.metadata["task"], s.metadata["seed"]) != (
            j,
            job["attempt"],
            job["task"],
            job["seed"],
        ):
            raise ValueError("wrong rollout identity")
        if group_staleness([s], job["version"]) != lag:
            raise ValueError("mixed actor versions")
        doc = [Step(**row) for row in torch.load(folder / f"{j}.pt", map_location="cpu", weights_only=True, mmap=True)]
        if s.tokens != [token for turn in doc for token in turn.ids]:
            raise ValueError("trajectory mismatch")
        old = []
        offset = 0
        for turn in doc:
            mask = [int(sampled(p, turn, i) is not None) for i in range(len(turn.ids))]
            end = offset + len(mask)
            if mask != s.loss_mask[offset:end]:
                raise ValueError("mismatched action mask")
            old.append(torch.tensor(s.rollout_log_probs[offset:end])[torch.tensor(mask, dtype=torch.bool)])
            offset = end
        records.append((doc, old, s.reward - sum(rewards) / len(samples)))
    return records, rewards, lag


def collect(a, p, net, meta, rank, width, device):
    i = meta["attempt"]
    seed = a.seed + i
    task = "bandit" if a.backend == "bandit" else a.task or random.Random(seed).choice(tasks())
    folder = a.out / "rollouts" / f"{i:06d}"
    job = dict(
        version=meta["step"],
        attempt=i,
        seed=seed,
        task=task,
        group=a.group,
        turns=a.turns,
        tokens=a.tokens,
        chunks=a.chunks,
        workers=a.workers,
    )
    state = get_model_state_dict(net, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if not dist.get_rank():
        folder.mkdir(parents=True, exist_ok=False)
        weights = {k.removeprefix("policy."): v for k, v in state.items()}
        if a.backend == "sglang":
            if a.init != "qwen" or not 1 <= a.workers <= a.group:
                raise ValueError("need full checkpoint and 1..group workers")
            from repro.training.export import export_weights

            # An immutable staging directory exists only until every actor shuts down.
            staging = tempfile.TemporaryDirectory(dir=folder, prefix="snapshot-")
            job["snapshot"] = Path(staging.name).name
            export_weights(weights, Path(staging.name) / "weights", job)
            del weights
            tmp = folder / "job.partial"
            tmp.write_text(json.dumps(job))
            tmp.replace(folder / "job.json")
        else:
            if a.init != "tiny":
                raise ValueError("local test actors are for tiny models")
            actor = build(p, "tiny", "cpu").eval()
            actor.load_state_dict(weights)
            settings = SimpleNamespace(**job, bandit=a.backend == "bandit", force_opening=False)
            generator = torch.Generator().manual_seed(seed)
            for j in range(a.group):
                write_sample(folder, job, j, p, sample(actor, p, settings, task, seed, generator))
    del state
    dist.barrier()
    deadline = time.monotonic() + a.timeout
    required = [folder / f"{j}.json" for j in range(a.group)]
    if a.backend == "sglang":
        required.extend(folder / f"{j}.done" for j in range(a.workers))
    while not all(f.exists() for f in required):
        if time.monotonic() > deadline or any(folder.glob("*.error")):
            raise RuntimeError(f"worker failed or timed out: {folder}")
        time.sleep(1)
    if not dist.get_rank() and a.backend == "sglang":
        staging.cleanup()
    return load_group(folder, job, p, rank, width)
