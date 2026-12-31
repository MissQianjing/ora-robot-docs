"""Fail on any change in preprocessing, routing, generated text, codes or decoded actions."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate):
    for key in (
        "input_sha256",
        "image_grid",
        "parameters",
        "tensors",
        "checkpoint_revision",
        "mrope_matches",
        "prompt",
    ):
        if candidate[key] != reference[key]:
            raise ValueError(f"{key} changed")
    if candidate.get("lora_sha256") != reference.get("lora_sha256"):
        raise ValueError("different LoRA weights")
    for a, b in zip(reference["turns"], candidate["turns"], strict=True):
        for key in (
            "route",
            "constrained_first_action",
            "generated_length",
            "input_length",
            "text",
            "fsq_ids",
            "action_ids",
        ):
            if a.get(key) != b.get(key):
                raise ValueError(f"{key} changed")
    expected = np.asarray(reference["turns"][-1]["actions"])
    actual = np.asarray(candidate["turns"][-1]["actions"])
    if actual.shape != (5, 20) or not np.isfinite(actual).all():
        raise ValueError("invalid action tensor")
    np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-6)
    return dict(
        inputs_match=True,
        text_matches=True,
        action_ids_match=True,
        action_max_abs_error=float(abs(expected - actual).max()),
        route_logits_match=all(
            a["route_logits"] == b["route_logits"] for a, b in zip(reference["turns"], candidate["turns"], strict=True)
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, nargs="?", default=Path(".cache/reference/result.json"))
    args = parser.parse_args()
    expected = Path(__file__).parent / "evidence/result.json"
    print(json.dumps(compare(json.loads(expected.read_text()), json.loads(args.candidate.read_text())), indent=2))
