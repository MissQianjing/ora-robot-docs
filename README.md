# 真机数据 → ORA 训练文档

输入相机画面、机器人状态、动作和任务指令，输出可追溯的图文样本或带动作的机器人轨迹文档。**AgiBot 是目前验证过完整轨迹导出的一个数据源。** 接入其他设备时可以复用质检、同步、运动学分析和语言标注。含动作的文档还需适配设备的控制定义。

**所有轨迹必须通过 EgoQC 0912。** 无论数据来源、是否已有标注、是否调用 Flora，都按相机逐路质检。只有全部 PASS 才能继续。REVIEW 和 REJECT 都停止当前轨迹，保留报告。批量任务继续处理其他轨迹。质检通过不等于自动标注已经人工验收。

## 先选入口

| 手头的数据 | 入口 | 质检 | 能得到什么 |
|---|---|---|---|
| 自采真机视频清单或已有图片帧索引 | robot_vl_pipeline.full | 强制逐路执行 EgoQC 0912 | 对齐数据、标注请求或草稿，有审核通过的问答可导出 VL 文档 |
| 仅检查视频质量、同步及运动信息 | robot_vl_pipeline.preprocess | 强制执行 EgoQC 0912 | report.json、通过后的对齐结果 |
| 已同步的 AgiBot Alpha 三路 MP4 + H5 | run_batch_ora.sh | 三路必须全部通过 EgoQC 0912 | 含机器人动作和图文文档的 documents.zip，自动回读，待审核 |
| EgoWhale-ARX 重定向数据 | robot_vl_pipeline.arx | 建立索引后由 full 强制质检 | EEF80 指定布局转通用索引，不能当作实采动作 |

## 处理流程

```text
原始真机视频、时间戳、状态、动作、任务指令
  ↓  按采集格式解码，建立轨迹索引，统一时钟
EgoQC 0912 基础视频质检 ── REVIEW / REJECT → 停止该轨迹，查看原因
  ↓  PASS
多相机、状态和动作对齐
  ↓
已有子任务边界或 Flora 切分 + 运动学分析 + 可选物体跟踪
  ↓
按时间整合证据帧和状态，生成语言标注
  ├─ 通用 VL 路径 → 审核问答 → 图文文档及媒体
  └─ 机器人路径 → 设备动作适配 → 轨迹对齐 → ORA 文档打包与回读
```

这是各模块的组合关系。通用入口可导入已有 Flora 结果，AgiBot 批处理可直接调 Flora。批处理先在三路解码帧上执行 EgoQC 0912，再切分和标注。当前批处理关闭物体跟踪，导出标记 test_only=true。动作仍使用 AgiBot 原生定义，未做 YAM 校准、动作 Token 化或训练。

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

## 2. 自采真机接入和质检

### 方式 A　直接输入视频

复制 [视频清单模板](examples/robot_videos.json) 到采集目录，填写任务、相机路径和采集时间。相机名称可自定义，路径相对清单目录或 source_root。默认使用第一路相机作为参考，可在配置中设置 reference。根据采集记录填写 states、actions、segments 和 qa。模板留空的状态和动作不会由模型补造。

- 恒定帧率的视频需显式提供 fps 和第一帧的 start_s，程序核对容器帧率。可变帧率或有硬件时间戳的相机使用 timestamps_s 数组代替上述两个字段，每一帧对应一个递增时间，单位为秒。
- 视频解码到新输出目录 input/frames，保留 input/episode.json 供追溯。需要预留无损 PNG 空间。解码失败或时间戳与帧数不一致时停止。
- 没有切分的通用轨迹默认作为整段处理。需要分段时提供 segments 或导入 Flora 结果。

```bash
python -m robot_vl_pipeline.full data/robot/robot_videos.json runs/video_001 examples/language.json
```

### 方式 B　输入已有图片帧

按原始时间戳建立 data/robot/episode.json。图片路径相对 source_root，帧 ID 在整条轨迹内唯一，每路时间严格递增，单位为秒。下面只展示字段，实测请填写完整序列。不同设备的原始文件需先做这一步适配。

```json
{
  "schema_version": "1.0", "episode_id": "robot_001", "task": "拿起水杯",
  "source_root": "frames",
  "cameras": {"head": [{"frame_id": "head_000", "timestamp_s": 0.0, "path": "head/000.jpg"}]},
  "states": [{"timestamp_s": 0.0, "left_ee_position": [0.1,0.2,0.3], "left_gripper": 1.0}],
  "actions": [{"timestamp_s": 0.0, "left_ee_position": [0.1,0.2,0.31], "left_gripper": 1.0}],
  "segments": [], "qa": []
}
```

### 单独检查质检结果

```bash
python -m robot_vl_pipeline.preprocess data/robot/episode.json runs/qc_001 examples/language.json
```

查看 runs/qc_001/report.json 的 qc.cameras 和 qc.decision。基础版 [EgoQC 0912](third_party/EgoQC-Merge-0912/configs/default.yaml) 逐路检查视频，记录分数、指标、复核及拒绝原因。整条轨迹取各路最差结果。REVIEW 需复核，REJECT 需排查数据。两者都不会自动切出有效片段。此步只检查画面质量，动作参数和标注内容另行验证。

### 从质检开始运行通用流程

以下命令包含上面的检查，无需先单独跑一次。输出目录必须在原始帧目录之外且尚未创建。

```bash
python -m robot_vl_pipeline.full data/robot/episode.json runs/robot_001 examples/language.json
```

- 默认示例配置用 5 毫秒同步容差，不指定模型时只准备语言请求。需要真实生成时，复制配置并在 language 内设置 local_path 为 Qwen3-VL-8B-Instruct 的本地绝对路径。
- 如果导入已有切分，追加 --flora /path/to/seg.json，文件需有匹配的 episode_id 和 segments，每段包含 start_s、end_s。同一时钟时在配置顶层加 "flora_clock": {}。
- 查看 status.json。qc_blocked 表示质检未通过，needs_annotation 表示还需标注，needs_review 表示需审核，exported 表示已有合格问答导出到 vl/documents.jsonl。
- 要发布新生成的草稿，人工逐条核对 language/drafts.jsonl，在 approval.json 中填写 episode_id、reviewer 和 approved_ids，再执行下方命令。Steering 单独写入 instructions.jsonl。

```bash
python -m robot_vl_pipeline.language publish runs/robot_001/language approval.json runs/approved_001
```

其他机型如需生成含动作的 ZIP，需对照 ora_documents.py 的 vectors 与 export 函数适配视角、采样率、左右臂顺序、坐标系、旋转和夹爪单位。仅修改目录名无法完成适配。

## 3. AgiBot Alpha 批处理输入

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

## 4. AgiBot 批量转换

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

## 5. 检查批处理结果

每条轨迹在输出目录下生成一个独立目录，名称来自输入绝对路径哈希。

| 文件 | 用途 |
|---|---|
| qc.json | 各视角的 EgoQC 0912 判定、指标和原因。通过后随 documents.zip 一同保存 |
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

失败后修复输入并重复原命令。成功项要求输入签名、包大小、PASS 报告及其摘要一致才可复用。旧版无质检的输出请换新目录重跑，失败轨迹从头重跑。更换模型、权重内容、提示词、推理后端或代码时使用新输出目录，避免复用旧结果。不同进程不要共用一个输出目录。更多细节见 [批量说明](BATCH_ORA.md)。

## 6. 模块与验证范围

| 模块 | 对应代码 |
|---|---|
| 调度、断点续跑、语言推理 | robot_vl_pipeline/batch_ora.py |
| Flora 常驻及窗口合批 | batch_flora.py、flora_windows.py |
| 同步、运动学和证据整合 | preprocess.py、sync.py、full.py |
| 自动标注及格式检查 | language.py |
| 轨迹对齐、导出、回读 | ora_documents.py、pack_ora.py、verify_ora_documents.py |
| 强制基础质检和可选目标跟踪 | basic_qc.py、object_tracking/，见 examples/ |

批量路径生成 Caption、CoT、Steering、VQA、Video QA。Reflection、离线 QA + DAgger 和 Resume 需要相应事件记录，当前批处理不生成。跟踪分支保留 Grounding DINO + SAM 2.1、SAM 3，需另配权重与环境。此库不包含公开 VL 数据集下载、训练框架部署或采集平台。

原管线在 AgiBot Alpha 清洗水瓶任务上测过两组不同轨迹。下表为迁移前的历史计时，包含启动、推理、打包与回读，当时尚未启用强制 QC 和跟踪，不代表当前版本耗时，不含数据下载解包。两组时长和用卡不同，不能直接相减推算切分开销。

| 路径 | 完成 | 视频总时长 | 整批耗时 | 图文文档 | 轨迹文档 |
|---|---:|---:|---:|---:|---:|
| native | 10/10 | 21 分 33 秒 | 16 分 52 秒 | 496 | 10 |
| flora | 10/10 | 18 分 33 秒 | 18 分 24 秒 | 514 | 10 |

third_party 保留 ORA 复现库、Flora、SAM 3 的相关源码和许可，以及 EgoQC 0912 基础质检所需模块。上游仓库裁剪了训练资产、测试素材及无关资源。模型按各自授权获取。
