"""Replay the recorded action chunks through IK and ABC physics, without loading the 9B model."""

import argparse
import json
from pathlib import Path

import numpy as np

from ora.playground.stations.abc_da import DaAbcStation


def replay(root):
    turns = json.loads((root / "turns.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    station = DaAbcStation(summary["task"], summary["seed"], "abc_crank", view=False, sim_clock="lockstep")
    try:
        cap = station.capture()
        n = resident = pos = 0
        job = None
        errors = []
        for turn in turns:
            if turn["route"] not in ("text", "action"):
                break
            if turn["route"] == "text":
                resident += turn["input_length"] + turn["generated_length"] + 1
                pos = turn["next_position"]
            if (turn["resident_tokens"], turn["next_position"]) != (resident, pos):
                raise ValueError("unexpected cache growth")
            errors.append(float(np.abs(cap["state"] - np.asarray(turn["state"])).max()))
            if turn["route"] == "text":
                continue
            chunk = np.asarray(turn["actions"])
            if chunk.shape != (5, 20) or not np.isfinite(chunk).all() or turn["chunk"] != n:
                raise ValueError(f"invalid chunk {n}")
            n += 1
            job = station.submit(chunk, lookahead=n < summary["chunks"])
            if n < summary["chunks"]:
                cap = station.capture_started(job, None).result(timeout=90)
        if n != summary["chunks"]:
            raise ValueError("incomplete trace")
        station.drain()
        if job is not None:
            job.done.result(timeout=90)
        final = station.capture()
        errors.append(float(np.abs(final["state"] - np.asarray(summary["final_state"])).max()))
        metrics = station.env.evaluate_task().to_info(squeeze=True)
        if max(errors) > 1e-5 or bool(metrics["success"]) != summary["metrics"]["success"]:
            raise ValueError(f"divergent replay: {max(errors)}")
        np.testing.assert_allclose(metrics["reward"], summary["metrics"]["reward"], atol=1e-6)
        return dict(
            chunks=n,
            turns=len(turns),
            max_state_error=max(errors),
            success=bool(metrics["success"]),
            reward=float(metrics["reward"]),
            cache_lengths_match=True,
        )
    finally:
        station.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("repro/evidence/rollout"))
    args = parser.parse_args()
    print(json.dumps(replay(args.input), indent=2))
