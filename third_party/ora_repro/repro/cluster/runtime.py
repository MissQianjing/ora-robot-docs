import os
from datetime import timedelta

import torch
import torch.distributed as dist


def start(cp):
    from megatron.core import parallel_state as ps

    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if gpu else "gloo", timeout=timedelta(minutes=90))
    if cp < 1 or dist.get_world_size() % cp:
        raise ValueError("world size must be divisible by context size")
    ps.initialize_model_parallel(
        context_parallel_size=cp, distributed_timeout_minutes=90, create_gloo_process_groups=False
    )
    return ps.get_context_parallel_group(), ps.get_data_parallel_group(), "cuda" if gpu else "cpu"


def stop():
    from megatron.core import parallel_state as ps

    ps.destroy_model_parallel()
    dist.destroy_process_group()
