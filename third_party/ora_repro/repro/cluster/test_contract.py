"""Protocol checks without a CUDA runtime."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from ora.rl.rollout.sglang_protocol import Qwen35SglangProtocolCfg

from .documents import Documents
from .engine import LoggedEngine, TrainProcessor


def test_scheduler_support():
    p = Qwen35SglangProtocolCfg(
        vocabulary_size=12,
        text_vocabulary_size=8,
        think_token_id=1,
        stop_token_id=2,
        done_token_id=10,
        action_schedule=((8, 9),) * 5,
    )
    processor = TrainProcessor()
    for ids, force, allowed in [
        ([], None, [1, 8, 9, 10]),
        ([], 1, [1]),
        ([1], 1, [*range(8), 10]),
        ([9], None, [8, 9]),
        ([8] * 5, None, [2]),
        ([8] * 5 + [2], None, [3]),
        ([1, 6, 2, 3], 1, [11]),
    ]:
        params = dict(
            one_model_protocol=p.model_dump_json(),
            suffix=[3, 11, 7],
            force=force,
            __req__=SimpleNamespace(output_ids=ids),
        )
        logits = torch.randn(1, 12)
        out = processor(logits.clone(), [params])
        assert torch.isfinite(out[0]).nonzero().flatten().tolist() == allowed
        if len(allowed) > 1:
            torch.testing.assert_close(out[0, allowed], logits[0, allowed])


def test_logged_engine():
    class Mock:
        async def async_generate(self, **kw):
            assert kw["return_logprob"] and kw["logprob_start_len"] == -1
            return {"meta_info": {"output_token_logprobs": [(-0.7, 8, None)]}, "output_ids": [kw["token"]]}

    m = LoggedEngine(Mock())
    asyncio.run(m.async_generate(token=8))
    assert m.lp == [-0.7]
    with pytest.raises(ValueError):
        asyncio.run(m.async_generate(token=9))


def test_documents(tmp_path):
    path = tmp_path / "input"
    path.write_text("a\nb\n\nc\n")
    doc = Documents(path, 2)
    first = [doc[i] for i in range(3)]
    assert sorted(first) == sorted([doc[i + 3] for i in range(3)])
    assert doc[1] == first[1]
    doc.stream.close()
