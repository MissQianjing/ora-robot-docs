# Ora 9B 复现记录

最新进度与多机入口见 [分布式训练说明](cluster/README.md)，实测结果见 [分布式验证记录](cluster/results.json)。

训练部分请先读 [中期训练与在线 Dr. GRPO](training/README.md)，包含 9B 单步实测、仿真回放、断点续训和逐项推断依据。下文的 LoRA 与独立损失属于早期对照实验。

本目录是对 [Amazon FAR 官方发布](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da) 的增量实现。上游文件保持原样。目标是验证公开权重、跨模态处理、动作生成和闭环执行，并把独立实现的训练实验与官方结果区分开。

## 实测结果

在 ABC 的 `put_plastic_bottles_in_bin`、seed 0 上，CPU 闭环运行 35 轮，包含 3 轮文本、32 个动作块，共 160 个 30 Hz 控制目标。为验证动作、IK 与状态反馈，本次选用 32 块短程窗口。达到上限时，官方评测器判定 6 个瓶子中有 1 个入桶（bottle_6），reward 为 0.166667，**success 为 false**。该任务在正式套件中的默认上限为 768 块，本次未跑完整试次。单条部分进度不能换算为任务成功率。

| 初始观测 | 夹爪接近瓶子 | 右臂移到桶口 | 最后观测 |
|---|---|---|---|
| ![初始](evidence/rollout/000.jpg) | ![接近](evidence/rollout/012.jpg) | ![移至桶口](evidence/rollout/020.jpg) | ![最后](evidence/rollout/end.jpg) |

- [原始计分](evidence/rollout/summary.json)与[逐轮记录](evidence/rollout/turns.json)包含末端状态、动作值、路由、驻留 token 和计时。动作轮耗时中位数约 11.07 秒，部分运行时另有校验进程，未做专用计时基准。
- 累计输入 32,102 个 token。三轮文本后全注意力缓存分别为 1,054、2,040 和 3,031 个 token，各动作轮结束后恢复至前一个文本轮的长度。[独立物理回放](evidence/replay.json)从同一 seed 重置并重放动作，逐轮及终态的 20 维测量状态最大绝对误差为 0，奖励与成功判定一致。
- [两次独立离线推理的对比](evidence/repeat.json)显示相同输入下生成文本、路由候选 logits、5 个动作码一致，100 个物理动作值最大绝对误差为 0。此结果只验证本机重复性，未建立 CPU 与官方 GPU 实现的数值等价性。

## 版本与证据

| 组件 | 实际版本或依据 |
|---|---|
| Ora | `a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da` |
| abc-rigor | `254140d84269579b9fda112be17b36b846449931`，与 [ABC 套件定义](../ora/playground/suites/abc_crank.json) 一致 |
| BF16 | [官方快照 88b95839](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713)，[逐文件清单](bf16.json) |
| 主权重 | 18,882,890,968 字节，SHA-256 为 `0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884` |
| 环境 | Linux x86_64，Python 3.12.13，PyTorch 2.12.1+cpu，Transformers 5.14.1，MuJoCo 4.0.1，OSMesa，详见 [依赖锁定](requirements.txt) |

[上游安装器](../scripts/playground_models.py) 锁定的 `0404873d4c50c5784e58eefa00f7404ef1327ede` 在本次访问中返回 404，[公开历史](https://huggingface.co/Amazon-FAR/Ora-BF16/commits/main) 未列出它。不能断定两版相同。实际从 Hugging Face 取元数据，从公开镜像分段取文件。下载器先请求固定提交，失败时允许从 main 取相同内容。验收始终依照固定清单，LFS 用 SHA-256，小文件用 Git blob ID。只下载 BF16 策略，无草稿模型。已完成[独立重验](evidence/checksums.txt)。

## 在本机复跑

在 Ora 根目录执行。已有模型约 19 GB，分段下载时需额外的合并空间。当前主机为 22 vCPU、64 GiB 内存，未发现 NVIDIA 设备。临时环境在 `/tmp/ora-ref`，机器回收后可通过安装脚本重建。脚本面向本次 Ubuntu 环境，需要 uv、curl、Git、gcc、系统 GL/LLVM 依赖。可用 `ORA_VENV` 改环境路径。若使用镜像，可在 setup 前指定 `HF_ENDPOINT=https://hf-mirror.com`。

```bash
cd /path/to/Ora
bash repro/setup.sh
source repro/env.sh
bash repro/test.sh
python -m repro.reference
python -m repro.compare
python -m repro.replay
python -m repro.rollout --seed 0 --chunks 32 --output .cache/trial-0
```

- 安装脚本恢复子模块、检查模型并准备两个场景包。若系统缺少 OSMesa，会用 apt-get download 下载并解包到项目缓存。运行脚本只连接本进程内的仿真环境。
- [离线样本](evidence/seed0/observation.json) 由 `python -m repro.capture --output .cache/capture` 用 abc_sim 直接重建。可用 `python -m repro.reference --sample .cache/capture --output .cache/new.json` 读取自定义样本。样本目录包含 top.jpg、left.jpg、right.jpg 及 observation.json，后者至少提供 prompt 和 20 维 state。
- 默认离线推理写到 `.cache/reference/result.json`，比较器读取随附的固定基准。不同主机、并行度或库版本可能产生浮点差异。闭环请使用空输出目录。留存的 [离线结果](evidence/result.json) 和 [闭环轨迹](evidence/rollout/turns.json) 分别来自原生场景和带背景纹理的官方 station，两组输入图像有差别。
- [测试](evidence/tests.txt) 覆盖 94 个上游用例和 5 个新增用例，包含令牌约束、输入哈希、状态与动作编解码、夹爪、播放、快速逆运动学和损失梯度。快速 IK 依赖 daqp 0.12.0，0.12.1 会触发回退。单测不会重新生成 9B 模型输出，完整推理和比较需按上面两条命令执行。

## 推理实现

[参考后端](reference.py) 使用 Transformers 的 Qwen3.5 与 PyTorch SDPA。严格匹配 760 个权重张量、9,441,393,904 个参数。用原文件恢复 688 个 BF16 和 72 个 FP32 张量，避免把 Gated DeltaNet 的 A_log、dt_bias 和归一化权重一起降精度。首轮在同一输入上逐元素核对上游与 Transformers 的三轴 M-RoPE 位置。

三路相机依次为主视角、左腕、右腕，分辨率 450×600。每路展开 266 个视觉 token。20 维测量状态按分位数归一化、256 档分箱。离线首轮共 924 个输入 token，自由选择文本或动作。文本结束后保留历史、重发同一观测并省略已给出的指令。首次动作的局部码为 `[3590, 3095, 3642, 769, 2500]`，加上 248077 即为词表 ID。5 个码共同表示 5 帧动作，另有强制结束符。每帧按左、右臂排列，每臂为相对于采样时实测末端位姿的平移和 Rot6D 旋转，加一个绝对夹爪命令。不可把各行逐帧累加或当成关节角。FSQ 参数取自快照，含 μ-law 30、4096 个码、训练偏移 5 步、重规划步长 5。

[闭环](rollout.py) 使用 DaAbcStation、原生 abc_crank、JPEG 85、锁步物理和上游 IK。遵循[服务端](../serving/sglang/serve.py)的首轮强制文本、文本后重用观测、动作开始时采集后继观测。8 个全注意力层在动作轮结束时移除该轮 KV，24 个 Gated DeltaNet 层保留卷积和递归状态。文本轮保留 KV 并更新位置。CPU 路径采用贪心解码，不含官方动作温度 0.05、top-k 25、重复保护、自适应温度和加速内核。仿真时间随模型暂停，不能从 30 Hz 控制采样率推导实时吞吐。

## 训练的公开信息与独立实现

[项目主页](https://ora-omni.github.io/)披露约 1.3 万小时机器人数据和 80.8 万份训练文档，约 96% 时长来自真机遥操作。中期训练从 Qwen3.5-9B 初始化，全参数下一词预测，混入通用视觉语言数据，完整轨迹打包到约 150 万 token，使用 256 张 H200 和 64 路上下文并行。动作历史按 2–6 步的跨度遮蔽约 10%，操作者错误保留在上下文中并屏蔽相应动作损失。主页还描述了自动标注和 Agentic DAgger。具体数据、标注流水线、训练超参数全表、中期权重和训练器未随此次发布提供。[官方 README](../README.md) 的训练与 RL 两节仍待发布。

- [fit.py](fit.py) 提供独立的小规模动作微调基线。冻结主干和编解码器，仅对共享输出层的 4096 个动作行加秩 8 的低秩更新。每条样本取 5 个因果对齐的位置，首位同时与文本和完成路由竞争，后四位只在动作码中计算交叉熵。默认用 AdamW，缓存冻结特征，适合小数据验证。未实现官方全参数中期训练或长序列分布式训练。
- `python -m repro.fit --smoke` 使用一条合成静止动作，验证 65,536 个可训练参数、梯度、保存和重载。[训练记录](evidence/fit.json) 只反映单例拟合。用 `python -m repro.fit --jsonl data.jsonl --output .cache/custom` 训练自己的小样本。每行 JSON 提供 `sample`（相对 JSONL 位置的观测目录）和 `actions`（5×20 实数数组，已按 5 步预测偏移对齐，不能用原始关节轨迹），可选 `prompt` 覆盖指令、`reply` 作为前一轮固定文本。用 `python -m repro.reference --lora .cache/custom/action_lora.safetensors --output .cache/adapted.json` 加载。本文所有策略结果都使用未适配的官方权重。
- [objectives.py](objectives.py) 依据主页描述独立实现令牌支持集上的条件对数概率和 Dr. GRPO 裁剪损失。去除强制位置，组内奖励只减均值，固定预算归一化，clip 为 0.2，检查调用方提供的 KL 小于 0.01 且滞后至多一次。仅测试数值和梯度。使用单位温度和完整合法支持集，不可直接给经过 top-k 或贪心采样的轨迹赋予相同的行为概率。主页报告的 104 任务、组大小 16、200 次更新、冻结视觉编码器、Adam 学习率 2×10⁻⁶ 的 Miles 训练未运行。

## 官方 GPU 评测入口

[脚本](gpu.sh) 复用显式 checkpoint 路径绕开失效下载提交，使用 SGLang BF16、关闭 DFlash2。需另开没有 CPU 环境变量的干净终端，满足[上游要求](../docs/workflows/evaluations.md)，安装阶段可能装系统依赖并下载全部场景。设置 `GPU` 选择单卡。入口仅做过 shell 语法检查，本机没有运行这些评测。

```bash
bash repro/gpu.sh abc-one
bash repro/gpu.sh abc-full
bash repro/gpu.sh erqa-one
bash repro/gpu.sh lmms-full
```

单次 ABC 任务使用 seed 0，全套为 29×20 次。每次输出到新目录，可用 OUTPUT_DIR 指定路径。官方全套应核查 report.json 中的任务数、错误数和 strict_percent。尚未验证官方成功率、视觉问答分数、百万 token 记忆、实时推理、低精度权重、DFlash2 和真机控制。
