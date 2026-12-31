from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5ForConditionalGeneration

from repro.reference import CKPT

BASE = Path(".cache/models/qwen-base")


def build(policy, init, device, flex=False, probe=False):
    cls = Qwen3_5ForConditionalGeneration
    attn = {"text_config": "flex_attention", "vision_config": "sdpa"} if flex else "sdpa"
    if init == "tiny":
        c = Qwen3_5Config.from_pretrained(CKPT)
        c.text_config.update(
            dict(
                num_hidden_layers=4,
                layer_types=["linear_attention"] * 3 + ["full_attention"],
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=32,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
            )
        )
        c.text_config.rope_parameters["mrope_section"] = [1, 1, 2]
        c.vision_config.update(dict(depth=1, hidden_size=32, num_heads=4, intermediate_size=64, out_hidden_size=32))
        c._attn_implementation = attn
        m = cls(c).float()
    else:
        base = AutoTokenizer.from_pretrained(BASE)
        n = policy.protocol.text_vocabulary_size
        v = policy.tok.get_vocab()
        if len(base) != n or any(v.get(k) != i for k, i in base.get_vocab().items()):
            raise ValueError("incompatible tokenizer")
        m, info = cls.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation=attn, output_loading_info=True)
        if any(info.get(k) for k in ["missing_keys", "mismatched_keys", "error_msgs"]) or any(
            not k.startswith("mtp.") for k in info["unexpected_keys"]
        ):
            raise RuntimeError(str(info)[:500])
        m.resize_token_embeddings(len(v), mean_resizing=False)
        # Original padded rows already overlap the FSQ range.
        with torch.no_grad():
            for table in (m.get_input_embeddings(), m.lm_head):
                table.weight[n:].normal_(std=m.config.text_config.initializer_range)
        if not probe:
            m.float()
    return m.to(device)
