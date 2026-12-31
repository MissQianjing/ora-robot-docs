# Ora 中期训练与在线强化学习复现

多机训练和 DCP 断点另见 [分布式实现](../cluster/README.md)。下文的单进程限制适用于本目录的参考入口。

这是可执行的单进程参考训练器。依据为 [Ora 项目页](https://ora-omni.github.io/)、[上游快照](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da)、[Ora-BF16 配置](https://huggingface.co/Amazon-FAR/Ora-BF16/blob/88b958391af7f29bcbbd166727d104d45391b713/ora_config.json) 和 [Qwen 基座快照](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)。项目页的 JS 快照 SHA-256 为 `84d0bd47b35b7ce2d9eedf92e0284a42fee01fb95426497ffe4dfbf17dd215b2`。上游 [README](../../README.md) 仍未给出训练器。以下各表将来源和补充假设分开。

## 实测范围

[机器可读记录](results.json) 取自本机 CPU 运行，环境见[主记录](../README.md)。所有训练示例使用真实 ABC 图像和人工构造的文字、静止动作标签。没有使用官方最终策略的语言或视觉权重初始化中期训练。

| 实验 | 结果 | 能说明什么 |
|---|---|---|
| [原尺寸单步](probe.py) | 9,441,393,904 参数，21 个目标 token，更新前后同样本 CE 8.227586 → 3.337392 | 全参数反传，视觉、语言、输出头裁剪前梯度范数分别为 980.76、507.84、30.70。仅验证首步，未保留 9B 训练权重或矩估计 |
| [缩小模型](model.py) | 16,341,436 参数，2 篇文档，29 个目标，4 步 CE 12.402617 → 12.396550 | 保留完整词表、视觉输入、3 层 GDN 和 1 层全注意力。第 3 步存盘后再跑 1 步与连续 4 步的模型、优化器、RNG 和元数据相同 |
| ABC 在线采样 | 同一任务 seed 0，两条轨迹各执行两个动作块，奖励均为 0，最大 logp 偏差 9.54×10⁻⁷ | 真实模拟器、图像、控制器、终局打分、缓存淘汰和回放校验通过。优势为零，未更新 |
| 独立合成测试 | 16 条单轮轨迹，以首个动作 token ID 是否为偶数给奖励，4 个正例。梯度范数 0.125392，56 个参数张量变化，21 个视觉张量完全相同 | 只验证优化链路。同步策略初始比率为 1，等长轨迹的中心化损失值恰为 0 仍有梯度。没有机器人成功率含义 |

未复现官方数据规模、256 张 H200 的并行吞吐、200 次真实奖励更新或 2,080 局评测。缺少原始数据、官方中期权重与训练系统。训练测试不构成泛化证据。

## 快速运行

从 Ora 根目录执行。新环境先按 [setup.sh](../setup.sh) 安装依赖和仿真资产。训练用发布包中的分词器、归一化统计、冻结 FSQ 和配置即可，`python -m repro.download --small` 可单独下载这些文件。

```bash
source repro/env.sh
bash repro/test.sh
bash repro/training/smoke.sh
python -m repro.training.base
python -m repro.training.probe
```

前两个测试不需要 Qwen 权重。smoke 每次使用新目录，图省时间关闭强制首轮推理，否则未训练的随机模型容易一直输出文字。脚本只允许 ABC 因整组同奖且保存了零更新断点而提前结束。base 按 [清单](base.json) 下载校验四个分片，约 19 GB，分段合并需额外空间。probe 在 64 GiB CPU 主机上用 BF16 权重、梯度检查点和分块 FP32 首步公式，梯度全局裁剪至 1 后按 AdamW 首步的 g/(|g|+ε) 更新并写回 BF16。它与长期训练的 FP32 主权重存在舍入差异。

### 自有数据与长程训练

[demo.jsonl](demo.jsonl) 展示每行一个独立文档。训练输入采用 30 Hz 同步后的测量和目标命令。相机目录参见 [seed0](../evidence/seed0)，包含 top.jpg、left.jpg、right.jpg 和 observation.json 中的 20 维 state 与 prompt。每臂依次为米制 xyz、旋转矩阵前两列和 [0,1] 夹爪。不要传关节角。

- 已对齐时直接提交 turns。每轮仅选一个目标。`actions` 是 5×20 相对动作，`absolute` 是 5×20 绝对末端命令，`answer` 可配 `reasoning`，`done: true` 仅用于末轮。机器人轮用 `sample`，首轮默认读目录指令，后续可用 `prompt` 加入纠偏或恢复提示。错误轮设置 `loss: false`。普通问答用 `images` 路径列表、prompt 和 answer，可用多帧图片，未实现原生视频时间编码。路径相对 JSONL。
- 未对齐时用 `python -m repro.training.align raw.jsonl episodes.jsonl`。每行含 `hz`、`frames` 和可选 `completed`。每帧含连续整数 tick、sample、20 维绝对 command 和可选 mistake。观测 t 对应 t+5 至 t+9，步长 5，尾部缺未来命令的窗口不生成标签。五帧任一错误则整个块屏蔽。只在实际完成时填 completed。时间断点会报错。
- 将机器人文档、问答、人工恢复或 DAgger 重标注片段按自有比例写入同一 JSONL。每轮训练遍历一次乱序文档，按 token 累计。官方没有披露通用视觉语言数据的混合比例，代码不自动将小时比例转换成文档比例。

以下命令供有足够容量的设备使用。**普通 9B 训练仅 FP32 参数、梯度与 Adam 两个矩就约需 141 GiB**，另需激活和临时空间。单进程不自动跨卡切分。本机请使用上面的 probe 或 `--init tiny`。示例 1000 步是占位实验预算。

```bash
python -m repro.training.train mid --data episodes.jsonl --device cuda --flex \
  --steps 1000 --save-every 50 --out runs/mid.pt
python -m repro.training.train rl --mid runs/mid.pt --device cuda --flex \
  --steps 200 --group 16 --lr 2e-6 --out runs/rl.pt
python -m repro.training.export runs/rl.pt runs/ora-bf16
```

续训时保持超参数不变，去掉 `--mid`，增加 `--resume runs/rl.pt`，`--steps` 表示目标总更新数。`--max-attempts` 默认累计 2000 次尝试，未达到更新数会保存并非零退出。自定义任务用 `--task put_plastic_bottles_in_bin`。运行前准备相应场景资产。中期断点检查 JSONL 哈希，外部图像和观测文件应保持不变。恢复中期训练要重新遍历已消费的 pack。导出器按官方 BF16 文件的键、形状、类型校验并复制配套配置，需要本地完整官方发布包。导出路径、CUDA 与 FlexAttention 未在本 CPU 机器做端到端验证。

## 方法对照与推断依据

| 环节 | 官方公开或代码可核对 | 本实现的推断与原因 |
|---|---|---|
| 初始化 | 从 Qwen3.5-9B 开始，新增 4096 个动作码和两个控制符。配置显示 FP32 master、丢弃 MTP | 具体 Qwen revision 未披露，固定到清单版本。校验前 248077 个 ID，扩到 252175。旧矩阵有 248320 行，因此连同重叠填充行一起按基座初始化标准差重置 |
| 动作 | [动作协议](../../ora/rl/rollout/sglang_protocol.py)、[控制器](../../ora/robot/controllers.py) 和配置提供五步、偏移 5、步长 5、μ=30、分位数归一化与固定编解码器 | 以测量时刻为锚，位置相减，旋转用 R目标 × R锚转置，夹爪保留绝对值。原始设备时钟同步和数据清洗未公开。直接复用发布的 FSQ 与统计，未重训该组件 |
| 监督目标 | 完整轨迹下一 token 预测，错误动作保留上下文并屏蔽损失 | [数据实现](data.py) 只监督助手内容、动作和结束符，完整词表 CE 按有效 token 平均，控制换行不计入。错误块不参与随机遮蔽。模板按实测生成格式构造，逐字段权重未公开 |
| 历史遮蔽 | 10% 动作轮、连续 2–6 步，替换为 action_mask | 每个动作码换一个占位符、保留 stop，整轮不算损失，以免模型学会预测占位符。连续可用段内按 p/(4−3p) 启动均匀长度的跨度，长段期望覆盖 p，短段可能偏低 |
| 长上下文 | 官方 256 H200、Megatron、64 路上下文并行、约 1.5M token，配置值 1499136。[淘汰实现](../../ora/models/qwen3_5/eviction.py) 定义保留区域与位置复用 | 一个逻辑 pack 内逐篇前向和累积梯度，避免 GDN 跨文档泄漏。保留文本轮完整图文，动作轮只在本步可见，GDN 连续。常规稠密掩码每篇上限 16384，超限报错。FlexAttention 提供稀疏掩码入口，未实现 Megatron 的上下文分片，预算值不保证百万 token 能放入显存 |
| 中期优化 | 原始学习率、调度、批量、总更新数、数据次序未公开 | [训练器](train.py) 使用 AdamW、恒定 1e-5、默认 β=(0.9,0.999)、权重衰减 0.01、全局梯度裁剪 1。选择保守的全参微调起点，视觉与语言一起更新。默认只跑一步避免误启大训练 |
| 采样 | 官网写明 Miles、SGLang、29 ABC + 75 桌面推理、组大小 16 | [在线实现](online.py) 用 HF 缓存解码和 ABC lockstep 同步采样。候选取 [ABC 29](../../ora/playground/suites/abc_crank.json) 与[三套推理 62+4+9](../../ora/sim/abc/tasks/reasoning_pnp/suites.py)，104 个唯一名称均通过注册表解析。名单按数量及公开评测集推断，不能确认训练划分。每次均匀抽一任务，同组固定初始 seed，独立抽 token |
| 解码与打分 | 使用官方合法支持集，推理与动作共享终局二元奖励，无框、格式或计划奖励 | 温度 1、无 top-k，保留精确行为 logp。参考服务强制首个 think，可关闭。强制 token 不入损失。限制 72 轮、每轮 512 token、64 块，取仿真结束时 success，不用 ever_success。长度、超时处理和采样温度未公开 |
| Dr. GRPO | 200 次更新、冻结视觉、Adam 2e-6、clip 0.2、无标准差归一化、KL 严格小于 0.01、滞后至多一次 | 组内减均值，按组大小×固定回复预算归一，避免实际长度加权。每组一次更新，逐轨迹反传。取 d=当前 logp−行为 logp，门控用行为样本均值 exp(d)−1−d 估计行为到当前的 KL。官方未给方向、估计器或归约方式。同步版本滞后为 0，门控主要检验采样与回放一致性。同奖整组跳过，避免 Adam 动量导致无信号更新 |

项目页约 1.3 万小时、80.8 万文档、96% 真机、3% 仿真遥操作、1% 合成描述的是数据来源。原始轨迹、自动标注器、特权 VLM 监督器、回滚策略、重标注规则和实际训练清单均缺失。实现可接收已纠偏的文档，未自动生成 Agentic DAgger 数据。缺少这些信息时，无法通过超参数对齐推导出官方成功率。
