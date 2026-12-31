"""CPU streaming reference on Ora's own lockstep ABC station."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ora.inference.streaming.backend import StreamingObservation
from ora.playground.presets import JPEG_QUALITY
from ora.playground.station_server import _jpeg
from ora.playground.stations.abc_da import DaAbcStation
from ora.robot.protocol import decode_jpeg_rgb

from .reference import CKPT, Policy, Session, as_inputs, generate, load_model


def jpeg(image):
    return _jpeg(image, JPEG_QUALITY)


def run(args):
    policy = Policy(CKPT)
    model, inventory = load_model(CKPT)
    session = Session()
    root = args.output
    if root.is_dir() and any(root.iterdir()):
        raise FileExistsError(f"select an empty --output directory, found {root}")
    root.mkdir(parents=True, exist_ok=True)
    station = DaAbcStation(args.task, args.seed, "abc_crank", view=False, sim_clock="lockstep")
    try:
        cap = station.capture(jpeg=jpeg)
        job = None
        sent = 0
        reason = "chunk_limit"
        turns = []
        while sent < args.chunks:
            t0 = time.monotonic()
            seq = len(turns)
            if seq >= 2 * args.chunks + 8:
                reason = "turn_limit"
                break
            images = tuple(decode_jpeg_rgb(buf, (450, 600, 3)) for buf in cap["jpegs"])
            obs = StreamingObservation(seq, 0, 60000, images, cap["state"])
            turn = policy.encoder.prepare(obs, prompt=station.prompt if seq == 0 else None)
            _, result = generate(model, policy, as_inputs(turn), args.max_tokens, session=session, force_text=seq == 0)
            result.update(elapsed_s=time.monotonic() - t0, state=cap["state"].tolist(), chunk=sent)
            turns.append(result)
            print(
                seq,
                result["route"],
                result.get("fsq_ids"),
                result.get("resident_tokens"),
                round(result["elapsed_s"], 2),
                flush=True,
            )
            (root / "turns.json").write_text(json.dumps(turns, indent=2, allow_nan=False) + "\n")
            if result["route"] == "text":
                continue
            if result["route"] != "action":
                reason = result["route"]
                break
            (root / f"{sent:03d}.jpg").write_bytes(cap["jpegs"][0])
            sent += 1
            job = station.submit(np.array(result["actions"]), lookahead=sent < args.chunks)
            if sent < args.chunks:
                cap = station.capture_started(job, jpeg).result(timeout=90)
        station.drain()
        if job is not None:
            job.done.result(timeout=90)
        final = station.capture(jpeg=jpeg)
        (root / "end.jpg").write_bytes(final["jpegs"][0])
        metrics = station.env.evaluate_task().to_info(squeeze=True)
        summary = dict(
            task=args.task,
            seed=args.seed,
            prompt=station.prompt,
            chunks=sent,
            stop=reason,
            text_turns=sum(t["route"] == "text" for t in turns),
            decoding="greedy",
            torch=torch.__version__,
            **inventory,
            final_state=final["state"].tolist(),
            metrics={k: np.asarray(v).tolist() for k, v in metrics.items()},
        )
        (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(summary)
    finally:
        station.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunks", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", default="put_plastic_bottles_in_bin")
    p.add_argument("--output", type=Path, default=Path(".cache/rollout"))
    args = p.parse_args()
    if args.chunks < 1 or args.max_tokens < 5:
        p.error("expected a positive chunk count and at least five tokens")
    run(args)
