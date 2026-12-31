"""Check the batch runtime without loading model weights or processing data."""
import argparse
import importlib
import os
from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "third_party/ora_repro"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--segments", choices=("flora", "native"), default="flora")
parser.add_argument("--model", default=os.getenv("ORA_QWEN", root/"weights/Qwen3-VL-8B-Instruct"))
args = parser.parse_args()
errors = []
for name in ["ffmpeg", "ffprobe"]:
    if not shutil.which(name):
        errors.append(f"PATH 缺少 {name}")
modules = ["robot_vl_pipeline.batch_ora", "torchvision", "accelerate"]
if args.segments == "flora":
    sys.path.insert(0, str(root/"third_party/Flora-TempSeg"))
    modules += ["batch_utils.api", "peft", "av"]
for name in modules:
    try:
        importlib.import_module(name)
    except Exception as exc:
        errors.append(f"{name}: {exc}")
try:
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        errors.append("当前进程看不到 CUDA GPU")
except Exception as exc:
    errors.append(str(exc))
models = [Path(args.model)]
if args.segments == "flora":
    models.append(Path(os.getenv("FLORA_BASE", root/"weights/Qwen3.5-9B")))
    adapter = Path(os.getenv("FLORA_ADAPTER", root/"weights/Flora-TempSeg"))
    for f in ("adapter_model.safetensors", "adapter_config.json", "SOURCE_MANIFEST.sha256"):
        if not (adapter/f).is_file():
            errors.append(f"缺少 {adapter/f}")
for folder in models:
    if not (folder/"config.json").is_file() or not any(folder.glob("*.safetensors")):
        errors.append(f"检查模型目录 {folder}")
if errors:
    sys.exit("\n".join(errors))
print("基础依赖、GPU 可见性及模型文件初检通过。请用一条轨迹验证实际推理。")
