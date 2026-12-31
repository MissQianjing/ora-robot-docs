# ORA 真机数据转训练文档

将已同步的 AgiBotWorld Alpha 三路视频、双臂状态、动作和任务指令，按轨迹导出成 ORA 复现库可回读的文档包。入口是 `run_batch_ora.sh`。单条和多条共用一套流程。

**交付边界**　批量入口从质检后开始，默认跳过 QC 和物体跟踪。输出有 `test_only=true` 标记，语言标注待审核，动作采用 AgiBot 原生定义。回读通过只说明格式和引用可用。没有做 YAM 校准、动作 Token 化或模型训练。

## 1. 准备环境

在解压后的项目根目录执行。建议 Linux、Python 3.12、NVIDIA GPU，系统安装带 libx264 的 FFmpeg 和 ffprobe。先按机器 CUDA 环境装配套的 PyTorch 和 torchvision，再装项目依赖。批量入口使用本地权重，无需在线推理服务。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision
python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
python -c 'import torch; print(torch.cuda.device_count())'
export PYTHONPATH="$PWD:$PWD/third_party/ora_repro:${PYTHONPATH:-}"
export TMPDIR="$PWD/runs/tmp"
mkdir -p "$TMPDIR"
```

基础测试可运行 `python -m unittest discover -s tests`。体验合成图文数据可用 `python -m robot_vl_pipeline demo --directory runs/demo`，目标目录须未创建。这个示例不加载大模型。

### 模型放哪里

模型和真实数据不随源码分发。默认按下表在仓库下查找，也可以设置环境变量指向已有的完整模型目录。环境变量使用绝对路径，不需要复制权重。

| 模型 | 默认路径 | 环境变量 | 何时需要 |
|---|---|---|---|
| Qwen/Qwen3-VL-8B-Instruct | weights/Qwen3-VL-8B-Instruct | ORA_QWEN | 两种模式都用 |
| nvidia/Flora-TempSeg | weights/Flora-TempSeg | FLORA_ADAPTER | 自动切分 |
| Qwen/Qwen3.5-9B | weights/Qwen3.5-9B | FLORA_BASE | 自动切分 |

Flora 使用完整的适配器快照，保留 SOURCE_MANIFEST.sha256 和其中列出的文件。版本和校验值见 [models.json](third_party/Flora-TempSeg/batch_utils/models.json)。已有共享模型时可参考下例，替换为本机挂载路径。

```bash
export ORA_QWEN=/path/to/Qwen3-VL-8B-Instruct
export FLORA_BASE=/path/to/Qwen3.5-9B
export FLORA_ADAPTER=/path/to/Flora-TempSeg
```

## 2. 准备输入

每个目录对应一条已解包轨迹。父目录可包含多条轨迹，程序递归查找 metadata.json。将带切分和不带切分的数据放在不同父目录，分别运行。

```text
data/native/episode_001/
├── metadata.json
├── proprio_stats.h5
├── head_color.mp4
├── hand_left_color.mp4
└── hand_right_color.mp4
```

三路必须为恒定 30 FPS，帧数均为 N，与 H5 时间戳数量一致。按帧序号配对，原始时间戳保留到导出包。若有丢帧或各设备时钟未校正，先完成同步。

| H5 路径 | 形状和含义 |
|---|---|
| timestamp | N，严格递增的纳秒时间戳 |
| {state,action}/end/position | N × 2 × 3，左右法兰位置，米 |
| {state,action}/end/orientation | N × 2 × 4，单位四元数 xyzw |
| {state,action}/effector/position | N × 2，状态为开度 mm，指令为闭合度 0～1 |

metadata.json 示例（假设共 600 帧）：

```json
{
  "episode_id": 1,
  "task_name": "Brush the water bottle",
  "label_info": {
    "action_config": [
      {"start_frame": 0, "end_frame": 300, "action_text": "Pick up the brush"},
      {"start_frame": 300, "end_frame": 600, "action_text": "Brush the bottle"}
    ]
  }
}
```

native 模式要求切分非空，起始帧严格递增。切分取相邻起始帧为边界，首段延伸到第 0 帧，末段覆盖到视频结束。导出时另校验原标注 end_frame 和 action_text，提示对齐到下一个 5 帧刻度。没有切分时用 flora 模式，只需 episode_id 和 task_name。若保留原 action_config，导出仍会使用其中的提示。

## 3. 运行

先选下面一种模式跑一条，确认成功再传父目录。检查脚本只查依赖、CUDA 可见性和部分文件，不会加载权重。

**已有子任务边界，单卡跳过 Flora**

```bash
export CUDA_VISIBLE_DEVICES=0
python check_setup.py --segments native
bash run_batch_ora.sh data/native/episode_001 --segments native --batch 4 --out runs/native
# 相同配置会跳过已成功的轨迹
time bash run_batch_ora.sh data/native --segments native --batch 4 --out runs/native
```

**没有边界，Flora 自动切分**

```bash
export CUDA_VISIBLE_DEVICES=0
python check_setup.py --segments flora
time bash run_batch_ora.sh data/unsegmented --segments flora --flora-gpu 1 \
  --flora-batch 4 --batch 4 --out runs/auto
```

Qwen 使用主进程可见的第一张卡。Flora 子进程单独设置 CUDA_VISIBLE_DEVICES 为 --flora-gpu。示例需要可使用 0、1 两张卡。单卡可试 --flora-gpu 0 并调低批量，但两个模型会同时驻留，须留足显存。默认 SDPA。安装兼容的 FlashAttention 2 后可设 ORA_ATTENTION=flash_attention_2 和 FLORA_ATTENTION=flash_attention_2。主进程和子进程都要能访问 TMPDIR，临时空间要容纳多路解码帧和打包副本。

## 4. 检查结果

每条轨迹在输出目录下生成一个独立目录，名称来自输入绝对路径哈希。

| 文件 | 用途 |
|---|---|
| source.json、seg.json | 原始路径和切分时间范围 |
| language/requests.jsonl | 模型请求及证据帧索引 |
| language/drafts.jsonl、invalid.jsonl | 通过格式校验的草稿和异常输出 |
| language/summary.json | 各类数量、推理耗时和请求数 |
| documents.zip | 交接时按整包拷贝，保留媒体和相对路径 |
| done.json、error.json | 完成记录或失败原因 |

```bash
python - <<'PY'
from pathlib import Path
import json, zipfile
out = Path("runs/native")  # 自动切分时换成 runs/auto
for d in sorted(p for p in out.iterdir() if p.is_dir()):
    print(d.name, (d/"source.json").read_text())
    if not (d/"done.json").exists():
        print("未完成，请检查 error.json")
        continue
    with zipfile.ZipFile(d/"documents.zip") as z:
        print(json.loads(z.read("ora_documents/verified.json")))
PY
```

包内 ora_documents/documents.jsonl 每行一份文档。每条轨迹含一份机器人文档和若干图文文档。Steering 写入轨迹提示，其他合格草稿生成图文文档。verified.json 记录回读统计，review.json 保存标注依据。导出时检查媒体、时间戳、动作及 ZIP CRC。出现 invalid.jsonl 记录时需看具体丢弃原因，即使任务成功也应抽查。

失败后修复输入并重复原命令。成功项按输入签名和包大小跳过，失败轨迹从头重跑。更换模型、权重内容、提示词、推理后端或代码时使用新输出目录，避免复用旧结果。不同进程不要共用一个输出目录。更多细节见 [批量说明](BATCH_ORA.md)。

## 5. 模块与验证范围

| 模块 | 对应代码 |
|---|---|
| 调度、断点续跑、语言推理 | robot_vl_pipeline/batch_ora.py |
| Flora 常驻及窗口合批 | batch_flora.py、flora_windows.py |
| 同步、运动学和证据整合 | preprocess.py、sync.py、full.py |
| 自动标注及格式检查 | language.py |
| 轨迹对齐、导出、回读 | ora_documents.py、pack_ora.py、verify_ora_documents.py |
| 可选的基础质检和目标跟踪 | basic_qc.py、object_tracking/，见 examples/ |

批量路径生成 Caption、CoT、Steering、VQA、Video QA。Reflection、离线 QA + DAgger 和 Resume 需要相应事件记录，当前批处理不生成。跟踪分支保留 Grounding DINO + SAM 2.1、SAM 3，需另配权重与环境。此库不包含公开 VL 数据集下载、训练框架部署或采集平台。

原管线在 AgiBot Alpha 清洗水瓶任务上测过两组不同轨迹。下表为迁移前的历史计时，包含启动、推理、打包与回读，跳过 QC 和跟踪，不含数据下载解包。两组时长和用卡不同，不能直接相减推算切分开销。

| 路径 | 完成 | 视频总时长 | 整批耗时 | 图文文档 | 轨迹文档 |
|---|---:|---:|---:|---:|---:|
| native | 10/10 | 21 分 33 秒 | 16 分 52 秒 | 496 | 10 |
| flora | 10/10 | 18 分 33 秒 | 18 分 24 秒 | 514 | 10 |

内部协作使用。third_party 保留 ORA 复现库、Flora、SAM 3 的相关源码和许可，以及 EgoQC 0912 基础质检所需模块。上游仓库裁剪了训练资产、测试素材及无关资源。模型按各自授权获取。
