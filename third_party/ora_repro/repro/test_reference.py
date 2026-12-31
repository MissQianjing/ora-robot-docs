import hashlib
import json

import numpy as np
import pytest
import torch

from .fit import label_codes
from .objectives import dr_grpo, token_log_probs
from .reference import CKPT, SAMPLE, Policy, as_inputs, read_sample


@pytest.fixture(scope="module")
def policy():
    return Policy(CKPT)


def test_inputs_match_saved_evidence(policy):
    obs, prompt = read_sample(SAMPLE)
    turn = policy.encoder.prepare(obs, prompt=prompt)
    evidence = json.loads((SAMPLE.parent / "result.json").read_text())
    assert turn.input_ids.numel() == 924
    assert turn.image_grid_thw.tolist() == [[1, 28, 38]] * 3
    for name, tensor in as_inputs(turn).items():
        assert (
            hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest() == evidence["input_sha256"][name]
        )


def test_decoder_matches_saved_evidence(policy):
    evidence = json.loads((SAMPLE.parent / "result.json").read_text())
    assert [turn["route"] for turn in evidence["turns"]] == ["text", "action"]
    t = evidence["turns"][1]
    assert not t["constrained_first_action"]
    assert t["fsq_ids"] == [3590, 3095, 3642, 769, 2500]
    assert t["action_ids"] == [i + 248077 for i in t["fsq_ids"]]
    chunk = policy.decoder.decode(t["action_ids"])
    np.testing.assert_allclose(chunk, t["actions"], atol=1e-6, rtol=1e-5)
    assert chunk.shape == (5, 20) and np.isfinite(chunk).all()
    assert np.all((chunk[:, [9, 19]] >= 0) & (chunk[:, [9, 19]] <= 1))


def test_codec(policy):
    hold = np.tile(policy.stats.action["offset"], (5, 1))
    ids = label_codes(policy, hold)
    assert len(ids) == 5 and all(0 <= i < 4096 for i in ids)
    decoded = policy.decoder.decode([x + 248077 for x in ids])
    assert np.abs(decoded[:, [0, 1, 2, 10, 11, 12]]).max() < 0.01
    for bad in (ids[:4], ids[:4] + [-1], ids[:4] + [4096]):
        with pytest.raises(ValueError):
            policy.codec.decode(bad)
    with pytest.raises(ValueError):
        label_codes(policy, hold[:4])


def test_joint_support(policy):
    p = policy.protocol
    ids = [248077] * 5 + [p.stop_token_id]
    logits = torch.zeros((6, p.vocabulary_size), requires_grad=True)
    logp, mask = token_log_probs(logits, ids, p)
    torch.testing.assert_close(logp, -torch.tensor([4098.0, 4096.0, 4096.0, 4096.0, 4096.0, 1.0]).log())
    assert mask.tolist() == [True] * 5 + [False]
    logp.sum().backward()
    assert logits.grad[-1].count_nonzero() == 0
    text, mask = token_log_probs(logits[:2], [p.think_token_id, p.stop_token_id], p, forced_opening=True)
    assert mask.tolist() == [False, True] and text[0] == 0
    with pytest.raises(ValueError):
        token_log_probs(logits[:2], [248077, p.stop_token_id], p)


def test_dr_grpo():
    old = torch.full((16, 4), -3.0)
    logp = old.clone().requires_grad_(True)
    valid = torch.tensor([[True, True, True, False]] * 16)
    reward = torch.tensor([1.0] * 4 + [0.0] * 12)
    args = (old, valid, reward)
    loss = dr_grpo(logp, *args, max_tokens=8, kl=0, lag=0)
    loss.backward()
    assert logp.grad[0, 0] == -0.75 / 128 and logp.grad[4, 0] == 0.25 / 128
    assert logp.grad[:, -1].count_nonzero() == 0
    clipped = old.clone()
    clipped[:4] += 1
    clipped[4:] -= 1
    clipped.requires_grad_()
    dr_grpo(clipped, *args, max_tokens=8, kl=0.009, lag=1).backward()
    assert clipped.grad.count_nonzero() == 0
    for kl, lag in [(0.01, 0), (0, 2)]:
        with pytest.raises(ValueError):
            dr_grpo(logp, *args, max_tokens=8, kl=kl, lag=lag)
