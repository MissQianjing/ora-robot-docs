# Ora 分布式训练与进度

截至本轮，已有可以执行的模型、中期训练器、分布式切分、RL 更新与仿真采样代码。[实测记录](results.json) 覆盖 CPU 训练和 64 进程的缩小算子。没有可用 GPU，本轮按用户要求跳过 GPU 和物理多机验证。不能据此认定 256 卡作业可直接投入生产，也没有复现官网成功率。

## 从模型到指标

| 环节 | 已实现和验证 | 仍缺什么 |
|---|---|---|
| 权重和架构 | [官方 BF16 推理复现](../README.md)，Qwen3.5-9B 语言和视觉主干，离散动作、控制符、冻结 FSQ、选择性淘汰。9B 全参首步已验证 | 依赖发布的动作编解码器及统计。没有从原始数据重训动作编解码器，未获得官方中期权重 |
| 数据 | [时间对齐、格式和监督规则](../training/README.md)，视觉问答、纠偏上下文、错误动作屏蔽、历史遮蔽，按 JSONL 字节偏移乱序读取 | 官方约 13k 小时、808k 文档、标注器、分布配方、完整 Agentic DAgger 回滚及重标注链路、原生视频监督仍缺失 |
| 分布式中期训练 | Megatron Core 进程组、CP 通信、FSDP2、梯度重算、分布式断点。缩小模型已完成 2×2 并行和精确续训 | 9B 长程收敛，CUDA 下 FLA、NCCL、显存与吞吐未测。尚未实现官方 Megatron 全栈和 1.5M token 多文档物理打包 |
| 在线 RL | 真正的 Miles 样本与组过滤接口、版本检查、终局奖励、分布式联合目标、单独的 SGLang 进程入口。CPU 真实模拟器两条同奖跳过，合成奖励完成更新 | SGLang 真实 GPU 输出与训练器回放尚未联调。没有原生 Miles Ray 训练调度、常驻推理引擎增量换权、200 步真实奖励训练 |
| 评测 | ABC 单任务闭环、104 个候选任务名称解析 | 原中期基线、全套场景验证、每任务 20 个固定 seed 的前后对照和真机验证 |

## 分布式方案的证据和选择

[官网](https://ora-omni.github.io/)给出中期训练使用 Megatron、256 张 H200、64 路上下文并行和约 150 万 token 完整轨迹打包。RL 使用 Miles、SGLang、200 步 Dr. GRPO、组大小 16、Adam 2e-6、冻结视觉、无标准差归一化、clip 0.2、KL < 0.01、滞后最多一次。[官方仓库](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da)未披露训练器。以下工程选择均为独立实现。

- **拓扑推断**。采用 [Megatron Core](https://github.com/NVIDIA/Megatron-LM) 0.20.1 的 parallel_state 建立 CP、DP 组，TP=PP=1。256/64 得到 4 个数据副本，只有前述假设下才成立。RL 用同一训练端以减少模型转换，官方没有说明 RL 也用 CP64。参数、梯度、优化器由 [PyTorch FSDP2](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) 在全体训练进程上分片，FP32 主权重、GPU BF16 计算、FP32 归约。未采用原生 Megatron-LM 模型和 distributed optimizer。
- **上下文并行推断**。[context.py](context.py) 按完整轮次连续切分，视觉输入和标签留在本地。位置偏移只累计已保留轮次，遵循[官方淘汰定义](../../ora/models/qwen3_5/eviction.py)。全注意力交换常驻 K/V，本轮使用右下对齐因果掩码。GDN 先交换卷积左边界，再将序列维重排到头维，恢复完整时间顺序后做递归，最后转回。CUDA 走 Megatron 的可求导 all_to_all，CPU 走 PyTorch 可求导 Gloo 实现。不是 NVIDIA 的标准环形注意力。
- **为什么 32 个 V 头能分 64 路**。同一头的递归状态沿值通道独立，Q/K、衰减和更新门共享。每个值头分成两半，各自递归，合并后再做门控归一化。64 进程用真实头数和缩小通道与未切分层核对。此方法会增加通信量。按轮数均分会受长推理轮影响，短于 CP 的文档尾部补无损失轮，效率低。超预算直接报错。
- **批次推断**。[训练器](train.py) 每个 DP 副本每个微步处理一篇完整文档，使用 --accum 累积。每次更新按所有实际监督 token 总数归一，抵消 FSDP 的全局平均。在 CP 组内复制 CPU 预处理，模型前向只处理本地轮次。1499136 是单篇上限，不能解读成已在该长度运行。数据集首次扫描按文件偏移建索引，尚未做跨机预处理缓存。
- **RL 推断**。固定 [Miles 提交](https://github.com/radixark/miles/tree/8d587ecb10b1614a1f2fd95dbe1f917e58f8ba3d) 作为接口参考，具体使用 Sample、WeightVersionsPerCall、reward_group_segments、group_staleness 和 apply_reward_nonzero_std_filter。后者仅用于识别同奖组，优势不除标准差。自定义数据通路将生成 token 压紧，图文观测和回合边界放在配套文件，不能把这些样本原样送给通用文本训练器。各 DP 副本分摊一组内的轨迹。同步每组一次更新，正常滞后为零。行为样本上以 exp(d)−1−d 的均值估计 KL，d 为当前减行为 logp。固定分母是组大小乘最大轮数乘每轮预算，动力学及奖励细节见[训练说明](../training/README.md)。
- **SGLang 推断**。复用 [Ora 指定的引擎补丁](../../envs/sglang/README.md)、[EngineSession](../../serving/sglang/serve.py) 和[协议掩码](../../ora/rl/rollout/sglang_protocol.py)。采用随机路由、首轮强制 think、单位温度、完整合法支持集。动作后的 stop、换行、会话结束哨兵和强制 think 不计梯度。检查实际返回的 token ID 和 logp 一一对应。每批在共享目录发布带版本的 BF16 快照，独立 actor 启动引擎，完成后关闭，训练端等待全部完成再释放临时权重。用这个慢速同步方案隔离不同版本和会话。没有使用官方未公开的权重广播、异步队列或 Ray 资源管理。

## 本机复测

在 Ora 根目录和既有 CPU 环境执行。需要机器允许回环套接字和多进程。全套包含 64 个短时 CPU 进程，较小机器可以单独运行前两项。每次使用新的输出目录。

```bash
source repro/env.sh
bash repro/cluster/setup.sh cpu
bash repro/cluster/cpu.sh 2 repro.cluster.check 2
bash repro/cluster/local_nodes.sh
bash repro/cluster/smoke.sh
```

本轮按分项执行验证。CP2 和 CP4 在 4 轮真实图文输入上核对 77 个参数张量，最大梯度绝对误差分别为 1.79e-6 和 2.26e-6。CP64 使用单机 64 个 Gloo 进程、319 个合成 token、一层 GDN 加一层注意力，保持 GDN 16/32 和注意力 16/4 头，通道缩小至 8，最大梯度误差 1.90e-6。未加载 64 份 9B，也未在该项初始化完整 Megatron 拓扑。

两个独立 torchrun 代理各两个进程，共用一台主机和回环网络。CP2×DP2 首步损失 12.402617，次步 12.400587。DCP 重建后模型和 Adam 状态与连续训练完全相同。16 条合成轨迹中 4 条正奖，梯度范数 0.12546，56 个参数张量改变，21 个视觉张量不变。真实 ABC 两条轨迹各两个动作块，均为零奖，按设计未更新并以尝试次数耗尽退出。它使用本地 HF 采样器，SGLang 仅做了掩码及模拟返回值的接口测试。

## 多机启动手册（待 GPU 验证）

1. 共享同一份代码、`.cache/models/qwen-base`、`.cache/models/policy-bf16`、任务资产、JSONL 与输出路径。先按[数据说明](../training/README.md)准备两份模型、abc-rigor 子模块与标注。所有训练节点使用一致的 Python 3.12、CUDA 版 Torch 2.12.1 / torchvision 0.27.1、NCCL 及兼容驱动。不要在 GPU 环境 source CPU 专用的 repro/env.sh。每个独立训练环境执行一次 `bash repro/cluster/setup.sh`，它保留已有 CUDA Torch。针对长轨迹另需测试匹配的 flash-linear-attention 及 causal-conv1d 版本，纯 PyTorch 路径只建议短序列排错。首次加载各进程仍完整实例化 9B 再分片，预留节点主存和启动显存。
2. 每节点由已有调度器各执行一次下面的命令。MASTER_ADDR 和端口全局相同，NODE_RANK 从 0 到 NNODES−1 不重复。示例使用每机 8 卡，先在两台机器各两卡、CP2、tiny 下验证，然后在 8 台机器用 CP64 验证 9B。32 台对应官方总卡数。只在每节点一进程启动 torchrun，不能让调度器每卡再启动一次。按机器实际配置 NCCL 网卡和 RDMA。脚本不创建或计费申请作业。

```bash
export MASTER_ADDR="${HEAD_NODE_IP:?}" MASTER_PORT=29520 NODE_RANK="${RANK_OF_NODE:?}"
export NNODES=2 NPROC_PER_NODE=2 CP=2
bash repro/cluster/launch.sh mid --init tiny --data repro/training/demo.jsonl \
  --steps 2 --save-every 1 --out /shared/ora/preflight

export NNODES=8 NPROC_PER_NODE=8 CP=64
bash repro/cluster/launch.sh mid --data /shared/ora/episodes.jsonl \
  --steps 2 --save-every 1 --out /shared/ora/mid-check
```

3. 仅使用含 ready.json 的 DCP 目录。续训使用 --resume 及相同配置，--steps 为目标总步数，--attempts 为累计尝试上限，超过 2000 步需相应调大。续训使用新输出路径。换阶段用 --mid，只载入模型，可重分片。单进程 .pt 和分布式 DCP 不可互换。可用 `python -m repro.cluster.export DCP目录 新HF目录` 将 9B 断点导出为 BF16，CPU 上会组装完整权重，需要足够内存，尚未实测 9B 导出。
4. Actor 端在独立 GPU 上按 [Ora 安装说明](../../envs/sglang/README.md)准备带补丁及 receipt 的 SGLang，版本为 0.5.23+miles.de700e69。模拟器在训练 Python 环境运行，经本地 Unix socket 将图像和指令传给独立引擎 Python。每个 actor 单独启动一次，ACTOR_INDEX 在全局唯一，ACTOR_GPU 是本机可分配的设备。示例为两个 actor，可位于不同物理机。共享目录需支持原子改名和跨机读写，保留大量轨迹和优化器分片，注意容量。

```bash
export OUT=/shared/ora/rl-check
export SGLANG_PYTHON=$PWD/envs/sglang/.venv/bin/python
ACTOR_INDEX=0 ACTOR_GPU=0 bash repro/cluster/actor.sh
# 在另一个独立进程执行
ACTOR_INDEX=1 ACTOR_GPU=1 bash repro/cluster/actor.sh
```

5. 训练节点沿用第 2 步的拓扑变量与相同的 OUT，示例先验证一组真实采样。两个中期检查步没有任务能力保证，零奖励会跳过，不能计为成功更新。正式训练需替换成经过充分中期训练的权重，去掉 --task 才从 104 个候选任务采样，将 --steps 设为 200，并按预算设置 --attempts。组大小必须被 DP 数整除。

```bash
export OUT=/shared/ora/rl-check
bash repro/cluster/launch.sh rl --backend sglang --workers 2 \
  --mid /shared/ora/mid-check/step-000002-attempt-000002 \
  --group 16 --task put_plastic_bottles_in_bin --steps 1 --attempts 1 --out "$OUT"
```

## 放大规模前的验收顺序

- 验证两个物理节点的 NCCL 通信和 DCP 读写，复核 tiny 模型梯度和续训。当前 loopback 验证不覆盖机间通信。
- 9B 从短轨迹开始测试 BF16、FSDP2、Megatron CUDA all-to-all、FLA 和选择性注意力，再增至 CP64。记录内存峰值、数据加载时间、通信等待和 tokens/s，逐段放大上下文。以同批较小数据核对未切分参考损失。
- 完成一次真实 SGLang 多轮采样。检查行为 logp、路由、动作 stop、保留位置、末态奖励和训练回放一致，拒绝非有限值、过期版本及超阈值组。检查真实异奖组带来策略变化且视觉参数不变。
- 准备数据与真实中期基线后才进行大规模训练及 104×20 前后评测。若吞吐不足，优先处理重复编码、短文档空闲分片、每组重启引擎和共享文件系统传输。
