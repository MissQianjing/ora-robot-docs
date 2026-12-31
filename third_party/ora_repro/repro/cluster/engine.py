"""One isolated Ora-patched SGLang engine per GPU, receiving prepared CPU observations."""

import asyncio
import json
import os
import sys
from multiprocessing.connection import Client
from pathlib import Path

from ora.models.qwen3_5.mrope import compute_mrope_positions
from ora.rl.rollout.sglang_protocol import Qwen35ProtocolLogitProcessor
from ora.rl.rollout.sglang_serving import SglangServingCfg, validate_serving_runtime
from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg


class TrainProcessor(Qwen35ProtocolLogitProcessor):
    """The playground greedily chooses the route; RL samples it unless explicitly forced."""

    def __call__(self, logits, custom_param_list):
        for row, params in zip(logits, custom_param_list, strict=True):
            ids = params["__req__"].output_ids
            p = json.loads(params["one_model_protocol"])
            newline, terminal, _ = params["suffix"]
            force = None
            if not ids:
                force = params.get("force")
            elif ids[-1] == p["stop_token_id"]:
                force = newline
            elif len(ids) > 1 and ids[-2] == p["stop_token_id"]:
                force = terminal
            if force is None:
                super().__call__(row[None], [params])
            else:
                row.fill_(-float("inf"))
                row[force] = 0
        return logits


class LoggedEngine:
    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, key):
        return getattr(self.engine, key)

    async def async_generate(self, **kwargs):
        out = await self.engine.async_generate(**kwargs, return_logprob=True, logprob_start_len=-1)
        pairs = out["meta_info"]["output_token_logprobs"]
        if [int(item[1]) for item in pairs] != list(out["output_ids"]):
            raise ValueError("SGLang did not return exact generated token log probabilities")
        self.lp = [float(item[0]) for item in pairs]
        return out


async def run(conn, folder):
    from serve import EngineSession, PreparedTurn
    from sglang import Engine

    from repro.cluster.engine import TrainProcessor as Processor

    validate_serving_runtime()
    job = json.loads((folder / "job.json").read_text())
    cfg = Qwen35SglangSessionCfg.model_validate(conn.recv())
    params = SglangServingCfg(
        max_context_tokens=cfg.max_context_tokens,
        max_total_tokens=cfg.max_context_tokens + 32,
        max_running_requests=1,
        decode_cuda_graphs=False,
        random_seed=job["seed"],
    ).engine_settings((folder / job["snapshot"] / "weights").resolve())
    engine = LoggedEngine(Engine(**params))
    session = None
    try:
        while True:
            req = await asyncio.to_thread(conn.recv)
            if req is None:
                break
            if "seed" in req:
                if session is not None:
                    await session.close()
                session = EngineSession(
                    engine, cfg, cfg.protocol, Processor.to_str(), req["terminals"], req["name"], req["seed"]
                )
                session.stop_ids = [session.terminal_id, cfg.protocol.done_token_id]
                await session.open()
                continue
            x = req["x"]
            ids = x["input_ids"][0]
            pos = compute_mrope_positions(ids, x["mm_token_type_ids"][0], x["image_grid_thw"], 2)
            prepared = PreparedTurn(ids, pos, x["pixel_values"].cuda(), x["image_grid_thw"])
            kind, tokens, _ = await session.generate(
                prepared, [1.0, 0, 1.0, 0], force=cfg.protocol.think_token_id if req["forced"] else None
            )
            if kind == "action":
                tokens = tokens + [cfg.protocol.stop_token_id]
            if kind == "truncated":
                tokens = tokens[: job["tokens"]]
                if cfg.protocol.stop_token_id in tokens:
                    tokens = tokens[: tokens.index(cfg.protocol.stop_token_id) + 1]
            conn.send((kind, tokens, engine.lp[: len(tokens)]))
    finally:
        if session:
            await session.close()
        engine.shutdown()


if __name__ == "__main__":
    with Client(sys.argv[1], family="AF_UNIX", authkey=bytes.fromhex(os.environ["ORA_AUTH"])) as conn:
        asyncio.run(run(conn, Path(sys.argv[2])))
