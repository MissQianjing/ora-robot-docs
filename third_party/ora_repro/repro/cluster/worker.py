"""Simulator side of the versioned Miles/SGLang rollout loop. Run once per actor GPU."""

import argparse
import json
import os
import secrets
import subprocess
import tempfile
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import torch

from ora.inference.streaming.backend import StreamingObservation
from ora.playground.stations.abc_da import DaAbcStation
from ora.robot.protocol import decode_jpeg_rgb
from repro.reference import CKPT, Policy, as_inputs
from repro.rollout import jpeg
from repro.training.data import Step

from .network import sampled
from .rollout import write_sample


def play(p, job, index, conn):
    env = DaAbcStation(job["task"], job["seed"], "abc_crank", view=False, sim_clock="lockstep")
    steps, lp = [], []
    count = 0
    reason = "turn_limit"
    try:
        cap = env.capture(jpeg=jpeg)
        conn.send(
            dict(
                seed=job["seed"] * job["group"] + index,
                name=f"ora-{job['attempt']}-{index}",
                terminals=(
                    p.tok.convert_tokens_to_ids("<|action_mask|>"),
                    p.tok.convert_tokens_to_ids("<|vision_pad|>"),
                ),
            )
        )
        for t in range(job["turns"]):
            images = tuple(decode_jpeg_rgb(buf, (450, 600, 3)) for buf in cap["jpegs"])
            obs = StreamingObservation(t, 0, 60000, images, cap["state"])
            x = as_inputs(p.encoder.prepare(obs, prompt=env.prompt if t == 0 else None))
            conn.send(dict(x=x, forced=t == 0))
            kind, ids, old = conn.recv()
            s = Step(x, ids, kind == "action", forced=t == 0)
            steps.append(s)
            if len(ids) != len(old) or len(ids) > job["tokens"]:
                raise ValueError("inconsistent SGLang length")
            lp.extend(v for k, v in enumerate(old) if sampled(p, s, k) is not None)
            if kind in ("truncated", "done"):
                reason = kind
                break
            if s.action:
                count += 1
                more = count < job["chunks"] and t + 1 < job["turns"]
                pending = env.submit(p.decoder.decode(ids[:-1]), lookahead=more)
                if not more:
                    reason = "chunk_limit" if count == job["chunks"] else "turn_limit"
                    break
                cap = env.capture_started(pending, jpeg).result(timeout=90)
        env.drain()
        if count:
            pending.done.result(timeout=90)
        return steps, torch.tensor(lp), int(env.env.evaluate_task().to_info(squeeze=True)["success"]), reason
    finally:
        env.close()


def serve(folder, job, index, p):
    root = Path.cwd()
    sg = root / "serving/sglang"
    key = secrets.token_bytes(32)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        socket = tmp + "/rpc"
        env = dict(
            os.environ,
            ORA_AUTH=key.hex(),
            OMNI_KEEP_ROUTES=str(p.protocol.think_token_id),
            PYTHONPATH=os.pathsep.join(map(str, [sg / "overlay", sg, root, sg / "deps"])),
            SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE="file://" + tmp + "/rendezvous",
            SGLANG_HOST_IP="127.0.0.1",
            HOST_IP="127.0.0.1",
            MASTER_ADDR="127.0.0.1",
            NCCL_SOCKET_IFNAME="lo",
            GLOO_SOCKET_IFNAME="lo",
            TP_SOCKET_IFNAME="lo",
        )
        for field in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_PORT", "VIRTUAL_ENV"):
            env.pop(field, None)
        exe = env.get("SGLANG_PYTHON", str(root / "envs/sglang/.venv/bin/python"))
        with Listener(socket, family="AF_UNIX", authkey=key) as listener:
            proc = subprocess.Popen([exe, "-m", "repro.cluster.engine", socket, str(folder)], env=env)
            try:
                listener._listener._socket.settimeout(120)
                with listener.accept() as conn:
                    conn.send(
                        dict(
                            protocol=p.protocol.model_dump(),
                            max_context_tokens=65536,
                            max_text_tokens=job["tokens"],
                            newline_token_id=p.newline,
                            image_token_id=p.tok.convert_tokens_to_ids("<|image_pad|>"),
                            hidden_size=4096,
                            capture_visual_features=False,
                        )
                    )
                    for j in range(index, job["group"], job["workers"]):
                        write_sample(folder, job, j, p, play(p, job, j, conn))
                    conn.send(None)
                if proc.wait(timeout=120) != 0:
                    raise RuntimeError("engine exited with failure")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--idle-timeout", type=int, default=5400)
    a = parser.parse_args()
    p = Policy(CKPT)
    deadline = time.monotonic() + a.idle_timeout
    while time.monotonic() < deadline:
        if (a.out / "finished.json").exists():
            return
        for file in sorted((a.out / "rollouts").glob("*/job.json")):
            folder = file.parent
            if (folder / f"{a.index}.done").exists():
                continue
            job = json.loads(file.read_text())
            if not 0 <= a.index < job["workers"]:
                raise ValueError("invalid actor index")
            (folder / f"{a.index}.claim").touch(exist_ok=False)
            try:
                serve(folder, job, a.index, p)
                (folder / f"{a.index}.done").touch()
            except Exception:
                (folder / f"{a.index}.error").write_text(traceback.format_exc())
                raise
            deadline = time.monotonic() + a.idle_timeout
        time.sleep(2)
    raise TimeoutError("actor idle")


if __name__ == "__main__":
    main()
