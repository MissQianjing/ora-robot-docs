# AgiBot 批量生成 ORA 测试文档

在 GPU 机器的 robot_vl_pipeline 仓库根目录运行。输入一个轨迹目录、多个目录，或包含多个轨迹子目录的父目录。每条轨迹需要 metadata.json（episode_id、task_name）、proprio_stats.h5 和 head_color.mp4、hand_left_color.mp4、hand_right_color.mp4。仅支持已同步的 30 FPS 双臂 AgiBot Alpha 数据。先按帧号对齐，导出阶段核实视频帧率、长度、状态及动作结构。

```bash
# 在本仓库根目录运行
export PYTHONPATH="$PWD:$PWD/third_party/ora_repro"
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 bash run_batch_ora.sh data/episode_001 \
  --out validation/my_batch --batch 4 --flora-gpu 1 --flora-batch 4
```

上例只处理一个完整样例。生产目录替换 data/episode_001。参数 --model 指定本地 Qwen3-VL-8B-Instruct 目录。FLORA_BASE 环境变量可覆盖 weights/Qwen3.5-9B。GPU 号为物理编号。模型在任务进程存活期间复用，退出后释放。Flora 使用官方切分器和 YAM 配置，每 80 秒分窗，每段内合批处理模型窗口，窗口交界处可能截断动作。Qwen 按图片数量分组批量生成，显存不足时递归减半重试。每条轨迹分别推理、校验和封包。

## 续跑

重复同一命令即可。输出按源目录绝对路径的哈希分开，source.json 记录源路径。done.json 记录输入大小、修改时间、模型路径、批大小、耗时、文档包大小和标注统计。续跑要求签名、包大小和通过的质检报告摘要匹配。无质检的旧版结果需更换目录重跑。失败项从轨迹开头重跑，error.json 记录异常，有失败时进程最终返回非零。改输入或模型配置请换新的输出目录。不要把两个批处理写到同一个目录。

documents.zip 内是独立的 documents.jsonl 及媒体、状态与时间信息。seg.json 保存时间段，language 下保存请求、待审核草稿和格式失败记录。切分前必须逐路通过 EgoQC 0912，保留 qc.json。任一路 REVIEW 或 REJECT 都会阻止该轨迹进入模型。物体跟踪关闭。未进行人工审核、YAM 动作校准或模型训练，输出仅供测试。没有失败、纠正、恢复事件时只生成五种常规标注。


脚本默认使用 GPU 0 的 SDPA，每批 4 条，CPU 线程数为 4。已安装 FlashAttention 2 时可设置 ORA_ATTENTION=flash_attention_2。直接调用 Python 模块默认使用 SDPA。切换算法时请指定新的输出目录。Flora 在 GPU 1 上按同一轮请求中的窗口合批，默认每批最多 4 个。处理多条输入时，前一条的 Qwen 推理及导出与后一条的切分可以并行，最多暂存两条轨迹。tmp 目录需有足够空间解码三路视频。每条轨迹的 elapsed 可能互相重叠，不可直接相加计算墙钟耗时。

## Flora 窗口合批

--flora-batch 控制 Flora，--batch 控制 Qwen。分别设置为 1 时逐条运行。长视频按 80 秒切成输入片段，片段内的多个模型窗口一次生成。片段之间、不同轨迹之间以及依赖首轮结果的修复轮次分别运行。复用原版取帧、提示、窗口 ID 和拼接策略。批内文本左补齐，视频特征与网格按窗口顺序拼接。显存不足自动拆半重试，单窗口回退至原始预测方法。批推理可能改变切分边界。切换推理设置时使用独立输出目录。
日志中 FLORA_BATCH 的 size 是单次成功生成的窗口数，seconds 为该次推理耗时。单窗口仍记录 FLORA_RUNTIME generation_end。
