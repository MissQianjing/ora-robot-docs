import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from ora.sim.abc.tasks.registry import resolve_task_spec
from repro.reference import CKPT, Policy

from .align import convert
from .data import Step, dense_mask, episode, forward, layout, mask_history, packs, relative
from .model import build
from .online import gate, tasks


@pytest.fixture(scope="module")
def policy():
    return Policy(CKPT)


def test_catalogue():
    assert len({resolve_task_spec(t).name for t in tasks()}) == 104


def test_alignment():
    row = dict(hz=30, frames=[dict(tick=i, sample=str(i), command=[i] * 20, mistake=i == 9) for i in range(15)])
    a, b = convert(row, Path("."), Path("."))["turns"]
    assert a["absolute"][0][0] == 5 and not a["loss"] and b["loss"] and b["absolute"][-1][0] == 14
    row["frames"][1]["tick"] = 5
    with pytest.raises(ValueError):
        convert(row, Path("."), Path("."))


def test_rotation():
    anchor = np.array([1, 2, 3, 0, 1, 0, -1, 0, 0, 0.7] * 2)
    out = relative(anchor, np.tile(anchor, (5, 1)))
    np.testing.assert_allclose(out, np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.7] * 2, (5, 1)), atol=1e-6)


def test_gate():
    old = [torch.zeros(2)]
    assert gate(old, old, 1)[0]
    assert not gate(old, old, 2)[0]
    assert not gate([torch.ones(2)], old, 0)[0]


def test_spans():
    steps = [Step({}, [], True) for _ in range(50000)]
    mask_history(steps, random.Random(0))
    assert 0.09 < sum(s.masked for s in steps) / len(steps) < 0.11


def test_eviction_and_labels(policy):
    path = Path(__file__).with_name("demo.jsonl")
    row = json.loads(path.read_text().splitlines()[0])
    row["turns"] += [dict(row["turns"][1], loss=False)]
    d = episode(policy, path.parent, row, 0, 0)
    assert not d[-1].supervise
    x, t, step, keep = layout(d, policy)
    for s, idx in zip(d, t, strict=True):
        assert x["input_ids"][0, idx + 1].tolist() == s.ids
    mask = dense_mask(step, keep)[0, 0]
    assert mask[t[2][0], t[0][0]] and not mask[t[2][0], t[1][0]]
    assert not mask[t[0][0], t[0][1]]
    n = len(step)
    assert len(list(packs([d, d], n))) == 2
    with pytest.raises(ValueError):
        list(packs([d], n - 1))
    mask_history(d, random.Random(0), 1)
    assert not any(s.masked for s in d)  # preserve mistakes and do not mask isolated turns
    d[-1].supervise = True
    mask_history(d, random.Random(0), 1)
    x, t, _, _ = layout(d, policy)
    assert x["input_ids"][0, t[1][:5] + 1].tolist() == [policy.tok.convert_tokens_to_ids("<|action_mask|>")] * 5


def test_causal_model(policy):
    torch.manual_seed(0)
    m = build(policy, "tiny", "cpu").eval()
    path = Path(__file__).with_name("demo.jsonl")
    d = episode(policy, path.parent, json.loads(path.read_text().splitlines()[0]), 0, 0)
    with torch.no_grad():
        h = forward(m, policy, d, 4096)
        d[-1].ids[0] += 1
        changed = forward(m, policy, d, 4096)
        torch.testing.assert_close(h[0], changed[0])
        torch.testing.assert_close(h[1][0], changed[1][0])
        assert not torch.equal(h[1][1], changed[1][1])


def test_text_and_action_replay(policy):
    from types import SimpleNamespace

    from repro.objectives import token_log_probs

    from .online import score

    torch.manual_seed(5)
    m = build(policy, "tiny", "cpu").eval()
    m.model.visual.requires_grad_(False)
    path = Path(__file__).with_name("demo.jsonl")
    d = episode(policy, path.parent, json.loads(path.read_text().splitlines()[0]), 0, 0)
    d[0].forced = True
    with torch.no_grad():
        hs = forward(m, policy, d, 4096)
        ref = []
        for s, h in zip(d, hs, strict=True):
            lp, mask = token_log_probs(m.lm_head(h), s.ids, policy.protocol, forced_opening=s.forced)
            ref.append(lp[mask])
    values = score(m, policy, SimpleNamespace(budget=4096, flex=False), d)
    torch.testing.assert_close(values, torch.cat(ref))
    assert len(values) == len(d[0].ids) - 1 + 5
    values.sum().backward()
    assert m.lm_head.weight.grad[policy.protocol.stop_token_id].norm() > 0
    assert m.lm_head.weight.grad[d[1].ids[0]].norm() > 0
    assert all(v.grad is None for v in m.model.visual.parameters())
