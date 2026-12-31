"""Short-context, batch-one Ora reference. CPU, greedy decoding, no speculative execution."""

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image
from safetensors import safe_open
from transformers import Qwen3_5ForConditionalGeneration

from ora.data.norm_stats import NormStatsRegistry
from ora.inference.qwen3_5_trt_chat import _load_chat_cfg
from ora.inference.streaming.backend import StreamingObservation
from ora.inference.streaming.trt_backend import Qwen35AdapterActionDecoder, Qwen35AdapterObservationEncoder
from ora.models.qwen3_5_action.sidecar import validate_action_sidecar_schema
from ora.rl.rollout.sglang_protocol import Qwen35SglangProtocolCfg
from serving.sglang.serve import CAMERAS, EMBODIMENT

from .download import MANIFEST, digest

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / ".cache/models/policy-bf16"
SAMPLE = ROOT / "repro/evidence/seed0"


def read_sample(directory):
    sample = json.loads((directory / "observation.json").read_text())
    images = tuple(np.asarray(Image.open(directory / f"{key}.jpg").convert("RGB")) for key in ("top", "left", "right"))
    state = np.asarray(sample["state"], np.float32)
    if state.shape != (20,) or not sample["prompt"].strip():
        raise ValueError("Expected 20D measured state and a non-empty instruction")
    return StreamingObservation(0, 0, 60000, images, state), sample["prompt"]


class Policy:
    def __init__(self, path):
        for e in MANIFEST["siblings"]:
            name = e["rfilename"]
            if name not in {".gitattributes", "README.md", "model.safetensors"} and not digest(path / name, e):
                raise ValueError(f"corrupt {name}")
        config = json.loads((path / "config.json").read_text())
        side = json.loads((path / "action_config.json").read_text())
        validate_action_sidecar_schema(config["ora_action_config"], side)
        cfg = _load_chat_cfg(path).model_copy(update={"attn_implementation": "sdpa"})
        self.adapter = cfg.adapter_cls(cfg)
        self.stats = NormStatsRegistry.from_json(str(path / "norm_stats.json")).get(EMBODIMENT)
        self.codec = self.adapter._action_tokenizer
        self.codec.validate_norm_stats(self.stats.action, cfg.action_norm_type)
        self.encoder = Qwen35AdapterObservationEncoder(
            self.adapter, self.stats, camera_keys=CAMERAS, embodiment_id=EMBODIMENT, device="cpu"
        )
        self.decoder = Qwen35AdapterActionDecoder(self.adapter, self.stats)
        self.tok = self.adapter.processor.tokenizer

        def single(text):
            (token,) = self.tok.encode(text, add_special_tokens=False)
            return token

        self.newline = single("\n")
        base = self.adapter.text_vocabulary_size
        stop = single("<|im_end|>")
        slots = self.codec.generation_schedule(base, stop, cfg.max_action_steps).allowed_ids_per_slot
        self.protocol = Qwen35SglangProtocolCfg(
            vocabulary_size=len(self.tok),
            text_vocabulary_size=base,
            think_token_id=single("<think>"),
            stop_token_id=stop,
            done_token_id=single("<|robot_task_done|>"),
            action_schedule=tuple(map(tuple, slots)),
        )
        if (base, len(self.tok), len(slots), cfg.trained_action_start_offset_steps, cfg.trained_replan_stride) != (
            248077,
            252175,
            5,
            5,
            5,
        ):
            raise ValueError("unexpected release contract")
        if self.tok.encode("<|action_0|><|action_4095|>", add_special_tokens=False) != [base, base + 4095]:
            raise ValueError("wrong action IDs")


def load_model(path):
    entry = next(e for e in MANIFEST["siblings"] if e["rfilename"] == "model.safetensors")
    if not digest(path / entry["rfilename"], entry):
        raise ValueError("BF16 policy SHA-256 mismatch")
    # Initialize the nonpersistent rotary buffers via HF; retain *all* stored parameter dtypes,
    # including the 72 FP32 tensors in the Gated DeltaNet layers.
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(info)
    with safe_open(path / "model.safetensors", framework="pt") as file:
        weights = {k: file.get_tensor(k) for k in file.keys()}
        model.load_state_dict(weights, strict=True, assign=True)
    model.requires_grad_(False).eval()
    inventory = dict(Counter(str(v.dtype) for v in model.parameters()))
    if inventory != {"torch.bfloat16": 688, "torch.float32": 72}:
        raise ValueError(inventory)
    return model, dict(tensors=inventory, parameters=sum(v.numel() for v in model.parameters()))


def as_inputs(turn):
    return dict(
        input_ids=turn.input_ids.long()[None],
        pixel_values=turn.pixel_values,
        image_grid_thw=turn.image_grid_thw.long(),
        mm_token_type_ids=turn.mm_token_type_ids[None],
    )


def append_turn(inputs, suffix, following):
    """Rebuild the short prefix without any eviction, including IM end and newline."""
    tail = torch.tensor([suffix], dtype=torch.long)
    other = as_inputs(following)
    return {
        "input_ids": torch.cat([inputs["input_ids"], tail, other["input_ids"]], 1),
        "mm_token_type_ids": torch.cat(
            [inputs["mm_token_type_ids"], torch.zeros_like(tail), other["mm_token_type_ids"]], 1
        ),
        **{k: torch.cat([inputs[k], other[k]]) for k in ("pixel_values", "image_grid_thw")},
    }


@dataclass
class Session:
    cache: object = None
    position: int = 0

    def commit(self, model, cache, ids, kind, newline, base, start):
        # Last sampled token is not yet forwarded. The final action code precedes the forced stop.
        end = ids[-2:] if kind == "action" else ids[-1:]
        offset = start + len(ids) - len(end)
        for i, token in enumerate([*end, newline]):
            out = model(
                input_ids=torch.tensor([[token]]),
                position_ids=torch.tensor([[offset + i]]),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
        if kind == "text":
            self.position = start + len(ids) + 1
        else:
            # Only the eight full-attention layers evict this turn. Keep GDN and convolution states.
            for layer, mode in zip(cache.layers, model.config.text_config.layer_types, strict=True):
                if mode == "full_attention":
                    layer.crop(base - layer.get_seq_length())
                    if layer.get_seq_length() != base:
                        raise RuntimeError("attention eviction failed")
        self.cache = cache


@torch.inference_mode()
def generate(model, policy, inputs, limit, action_only=False, session=None, force_text=False):
    protocol = policy.protocol
    ids = []
    kwargs = {}
    if session is not None:
        base = 0 if session.cache is None else session.cache.get_seq_length()
        positions, _ = model.model.get_rope_index(
            inputs["input_ids"], inputs["mm_token_type_ids"], inputs["image_grid_thw"]
        )
        positions += session.position
        start = int(positions.max()) + 1
        kwargs = dict(position_ids=positions, past_key_values=session.cache)
    out = model(**inputs, use_cache=True, logits_to_keep=1, **kwargs)
    first_logits = out.logits[0, -1].float()
    support = torch.tensor(protocol.action_schedule[0])
    best_action = int(support[first_logits[support].argmax()])
    route = {str(i): first_logits[i].item() for i in (protocol.think_token_id, protocol.done_token_id, best_action)}
    for step in range(limit):
        decision = protocol.decision(ids)
        allowed = protocol.action_schedule[0] if step == 0 and action_only else decision.allowed_token_ids
        scores = out.logits[0, -1]
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite logits")
        if decision.kind == "text":
            token = int(scores[: protocol.text_vocabulary_size].argmax())
            if scores[protocol.done_token_id] > scores[token]:
                token = protocol.done_token_id
        else:
            support = torch.tensor(allowed)
            token = int(support[scores[support].argmax()])
        if step == 0 and force_text:
            token = protocol.think_token_id
        ids.append(token)
        if token in (protocol.stop_token_id, protocol.done_token_id):
            break
        if len(ids) == len(protocol.action_schedule) and ids[0] in protocol.action_schedule[0]:
            terminal = protocol.decision(ids)
            if not terminal.forced or terminal.allowed_token_ids != (protocol.stop_token_id,):
                raise ValueError("unexpected terminal action protocol")
            ids.append(protocol.stop_token_id)
            break
        if step + 1 < limit:
            pos = None if session is None else torch.tensor([[start + step]])
            out = model(
                input_ids=torch.tensor([[token]]),
                position_ids=pos,
                past_key_values=out.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    if ids[-1] == protocol.done_token_id:
        kind = "done"
    elif ids[-1] != protocol.stop_token_id:
        kind = "truncated"
    elif ids[0] == protocol.think_token_id:
        kind = "text"
    else:
        kind = "action"
    result = dict(
        route=kind,
        constrained_first_action=action_only,
        route_logits=route,
        input_length=inputs["input_ids"].numel(),
        generated_length=len(ids),
    )
    if kind == "action":
        chunk = policy.decoder.decode(ids[:-1])
        if chunk.shape != (5, 20) or not np.isfinite(chunk).all():
            raise ValueError("invalid action chunk")
        result.update(
            action_ids=ids[:-1], fsq_ids=[i - protocol.text_vocabulary_size for i in ids[:-1]], actions=chunk.tolist()
        )
    elif kind == "text":
        result["text"] = policy.tok.decode(ids, skip_special_tokens=False)
    if session is not None and kind in ("text", "action"):
        session.commit(model, out.past_key_values, ids, kind, policy.newline, base, start)
        result.update(
            resident_tokens=session.cache.get_seq_length(), next_position=session.position, forced_opening=force_text
        )
    return ids, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=Path, default=SAMPLE)
    ap.add_argument("--checkpoint", type=Path, default=CKPT)
    ap.add_argument("--output", type=Path, default=ROOT / ".cache/reference/result.json")
    ap.add_argument("--lora", type=Path)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--action-only", action="store_true", help="diagnostic first-slot constraint")
    args = ap.parse_args()
    if args.max_tokens < 5:
        ap.error("at least 5 tokens required")
    policy = Policy(args.checkpoint)
    obs, prompt = read_sample(args.sample)
    turn = policy.encoder.prepare(obs, prompt=prompt)
    inputs = as_inputs(turn)
    print("Prepared", prompt, turn.input_ids.shape, turn.image_grid_thw, flush=True)
    model, inventory = load_model(args.checkpoint)
    if args.lora:
        from .fit import attach

        attach(model, args.lora, policy.protocol.text_vocabulary_size)
    pos, _ = model.model.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"], inputs["image_grid_thw"])
    torch.testing.assert_close(pos, turn.position_ids, rtol=0, atol=0)
    print("Loaded", inventory, flush=True)
    report = dict(
        lora_sha256=hashlib.sha256(args.lora.read_bytes()).hexdigest() if args.lora else None,
        checkpoint_revision=MANIFEST["sha"],
        **inventory,
        prompt=prompt,
        torch=torch.__version__,
        transformers=transformers.__version__,
        threads=torch.get_num_threads(),
        image_grid=turn.image_grid_thw.tolist(),
        mrope_matches=True,
        turns=[],
        input_sha256={
            k: hashlib.sha256(v.contiguous().view(torch.uint8).numpy()).hexdigest() for k, v in inputs.items()
        },
    )
    for index in range(2):
        start = time.monotonic()
        ids, result = generate(model, policy, inputs, args.max_tokens, args.action_only)
        result["elapsed_s"] = time.monotonic() - start
        print(index, result["route"], result["generated_length"], result["elapsed_s"], flush=True)
        report["turns"].append(result)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if result["route"] != "text" or index:
            break
        inputs = append_turn(inputs, ids + [policy.newline], policy.encoder.prepare(obs, prompt=None))


if __name__ == "__main__":
    main()
