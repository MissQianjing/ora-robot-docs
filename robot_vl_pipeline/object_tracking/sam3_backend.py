"""Local Meta SAM 3 only. No fallback to synthetic detections."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "third_party/sam3"


def checkpoint_path(value=None):
    value = value or os.getenv("SAM3_CHECKPOINT")
    return Path(value).expanduser().resolve() if value else ROOT / "weights/sam3.pt"


def factory():
    if not (SOURCE / "sam3/model_builder.py").is_file():
        raise ImportError(f"missing official source {SOURCE}")
    sys.path.insert(0, str(SOURCE))
    import sam3
    if not Path(sam3.__file__).resolve().is_relative_to(SOURCE):
        raise ImportError("another sam3 version was already imported")
    from sam3.model_builder import build_sam3_video_predictor
    return build_sam3_video_predictor


def check(value=None):
    path = checkpoint_path(value)
    status = dict(source=str(SOURCE), checkpoint=str(path),
                  checkpoint_present=path.is_file() and path.stat().st_size > 1024)
    try:
        import torch
        status.update(torch=torch.__version__, cuda_build=torch.version.cuda,
                      gpu_count=torch.cuda.device_count(), cuda_available=torch.cuda.is_available())
        factory()
        status["imports"] = True
    except Exception as exc:
        status.update(imports=False, error=f"{type(exc).__name__}: {exc}")
    return status


def load(cfg):
    import torch
    path = checkpoint_path(cfg.get("checkpoint"))
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("SAM 3 requires CUDA PyTorch and a visible NVIDIA GPU")
    if not path.is_file() or path.stat().st_size <= 1024:
        raise FileNotFoundError(f"provide a local SAM 3 checkpoint at {path} or set SAM3_CHECKPOINT")
    return factory()(checkpoint_path=str(path), gpus_to_use=[int(cfg.get("gpu",0))])


def propagate(model, directory, target, count):
    sid = model.handle_request(dict(type="start_session", resource_path=str(directory),
                                    offload_video_to_cpu=True))["session_id"]
    try:
        model.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=target))
        expected = 0
        for item in model.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
                                                    start_frame_index=0, propagation_direction="forward")):
            if item["frame_index"] != expected or expected >= count:
                raise ValueError("unexpected SAM 3 frame index")
            yield expected, item["outputs"]
            expected += 1
        if expected != count:
            raise ValueError(f"incomplete SAM 3 results {expected}/{count}")
    finally:
        model.handle_request(dict(type="close_session", session_id=sid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    status = check(parser.parse_args().checkpoint)
    print(json.dumps(status, indent=2))
    raise SystemExit(0 if status["imports"] and status["checkpoint_present"] and
                     status.get("cuda_build") and status.get("cuda_available") else 1)
