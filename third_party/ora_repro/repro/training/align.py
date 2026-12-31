"""Convert uniform 30 Hz, synchronized measured frames and absolute commands into whole episodes."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def convert(record, src, dst):
    frames = record["frames"]
    if record["hz"] != 30 or len(frames) < 10:
        raise ValueError("need at least ten 30 Hz frames")
    if [f["tick"] for f in frames] != list(range(frames[0]["tick"], frames[0]["tick"] + len(frames))):
        raise ValueError("time discontinuity, split episode or synchronize first")
    turns = []
    for i in range(0, len(frames) - 9, 5):
        frame = frames[i]
        obs = {"sample": os.path.relpath(src / frame["sample"], dst)}
        if "prompt" in frame:
            obs["prompt"] = frame["prompt"]
        if "answer" in frame:
            turns.append(dict(**obs, answer=frame["answer"], reasoning=frame.get("reasoning", "")))
            obs.pop("prompt", None)
        future = frames[i + 5 : i + 10]
        commands = np.asarray([f["command"] for f in future], dtype=float)
        if commands.shape != (5, 20) or not np.isfinite(commands).all():
            raise ValueError("need finite absolute 20D commands")
        turns.append(dict(**obs, absolute=commands.tolist(), loss=not any(f.get("mistake", False) for f in future)))
    if record.get("completed", False):
        turns.append(dict(sample=os.path.relpath(src / frames[-1]["sample"], dst), done=True))
    return dict(turns=turns)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    a = ap.parse_args()
    with a.source.open() as src, a.dest.open("x") as out:
        for line in src:
            out.write(json.dumps(convert(json.loads(line), a.source.parent, a.dest.parent)) + "\n")
