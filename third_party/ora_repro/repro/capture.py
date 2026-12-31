"""Render a synchronized ABC reset with native crank grippers. No robot connection."""

import argparse
import json
from pathlib import Path

import abc_sim
import mujoco
import numpy as np
from omni_yam.kinematics import STATION_MJCF, canonical_from_open_grippers, package_root
from PIL import Image

from ora.playground.presets import JPEG_QUALITY
from ora.robot.yamctl import EefStateEncoder
from ora.sim.abc.assets import ensure_scene_assets
from ora.sim.abc.tasks.eval_defaults import resolve_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="put_plastic_bottles_in_bin")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--output", default=Path(".cache/capture"), type=Path)
    args = parser.parse_args()
    ensure_scene_assets(abc_sim.resolve_task(args.task).env_task)
    env = abc_sim.make_env(task=args.task, render_cameras=False, chunk_dim=1, control_decimation=1)
    try:
        env.forget_arm_state()
        obs, _ = env.reset(seed=args.seed, randomize=True)
        q = canonical_from_open_grippers(env.get_state())
        state = EefStateEncoder(package_root() / STATION_MJCF).encode(q)
        env.model.vis.quality.offsamples = 2
        env.model.light_castshadow[:] = False
        mujoco.mj_forward(env.model, env.data)
        args.output.mkdir(parents=True, exist_ok=True)
        with mujoco.Renderer(env.model, height=450, width=600) as renderer:
            for name in ("top", "left", "right"):
                renderer.update_scene(env.data, camera=name)
                rgb = renderer.render()
                if rgb.shape != (450, 600, 3) or np.std(rgb) < 1:
                    raise ValueError(f"invalid {name} frame")
                Image.fromarray(rgb).save(args.output / (name + ".jpg"), quality=JPEG_QUALITY)
        sample = dict(
            task=args.task,
            seed=args.seed,
            prompt=resolve_prompt(args.task, obs["prompt"]),
            state=state.tolist(),
            joints=q.tolist(),
            mujoco=mujoco.__version__,
        )
        (args.output / "observation.json").write_text(json.dumps(sample, indent=2) + "\n")
        print(sample)
    finally:
        env.close()


if __name__ == "__main__":
    main()
