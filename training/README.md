# 用自备数据训练 FeiYing

V3 从本地 Qwen3.5-9B 底座开始，以 ms-swift 进行监督微调（SFT）。训练更新语言模型和视觉对齐层，冻结 ViT。历史训练日志记录了约 89.94 亿个可训练参数，占总参数的 95.58%。此处提供训练入口与 ZeRO-3 配置。原始数据、权重和历史训练环境镜像均未包含。

## 预览配置与检查自备数据

在仓库根目录运行 `python training/launch.py --mode full` 即可预览训练命令，无需 GPU、训练依赖或本地数据。训练入口接收已准备好的多模态 JSONL。参见[数据流程与来源](../docs/data.md)。

默认路径为 `data/train_v3.jsonl` 和 `data/val_v3.jsonl`。也可以用 `--train` 和 `--val` 指定其他文件。下方的 `--check` 命令检查两个文件是否指向同一位置、图片路径是否存在、占位符数量和监督掩码是否正确。内容去重、图片解码和标签质量需单独验证。

每行需包含 `messages` 和 `images`。图像路径按文本中 `<image>` 的顺序排列。建议用绝对路径，移动数据后重新生成清单。历史 assistant 消息设置 `loss: false`，最后一条 assistant 设置 `loss: true`。例如，用户在填表期间临时改口，之前的动作仍保留在上下文中，只有当前回合的正确回复提供监督。模型模板关闭原生思考模式，协议里的 `THINK:` 和 `NOTE:` 仍可作为普通文本学习。

## 用自己的数据运行

实际训练需要独立的 Linux CUDA 环境，安装兼容的 PyTorch、Transformers、ms-swift 和 DeepSpeed。请确认当前 Python 环境的 `swift sft` 支持 Qwen3.5 和下列参数。历史记录未附完整依赖锁，迁移环境时先做三步试跑。准备好本地模型目录、已获授权的样本和足够的 CPU 内存、磁盘空间。

```bash
# 在 Bash 中设置输入，路径相对当前工作目录
inputs=(--model models/Qwen3.5-9B --train data/train_v3.jsonl --val data/val_v3.jsonl)
python training/launch.py "${inputs[@]}" --check
python training/launch.py "${inputs[@]}" --mode smoke --output runs/v3-smoke --run
```

确认试跑能完成优化与验证，损失为有限值，并检查梯度、显存和图像读取情况。正式训练从指定底座重新开始。

```bash
python training/launch.py "${inputs[@]}" --mode full --output runs/v3-full --run
```

仅 `--run` 会启动训练。启动器拒绝覆盖现有输出目录。若首次启动失败，请检查保留的目录并为下一次指定新路径。正式配置仅保存模型权重，不能用于精确恢复优化器状态。

## 训练配置与可调整项

| 项目 | V3 配置 |
| --- | --- |
| 设备 | 单机 3 × RTX 4090，每卡 24 GB |
| 训练方式 | `--tuner_type full`，BF16，SDPA，梯度检查点 |
| 资源分配 | [DeepSpeed ZeRO-3](zero3.json)，优化器状态卸载到 CPU，模型参数留在 GPU 分片上 |
| 输入 | `max_length=8704`，`IMAGE_MAX_TOKEN_NUM=576`，`loss_scale=last_round` |
| 优化 | AdamW，学习率 2e-6，余弦调度，预热比例 5%，权重衰减 0.01 |
| 三步试跑 | 单卡批量 1，累积 4 步，第 3 步验证，不保存权重 |
| 正式训练 | 1 个 epoch，单卡批量 1，累积 16 步，每 100 步验证，每 150 步保存，最多保留 2 份 |

V3 的名义全局批量为 3 × 1 × 16 = 48，共完成 418 次优化器更新。使用自备数据时，实际步数取决于样本量和设备数。

启动器优先使用 `--devices`，其次继承 `CUDA_VISIBLE_DEVICES`，未指定时使用 `0,1,2`。单节点进程数跟随设备列表。减少卡数会改变全局批量和每卡显存开销。两项 NCCL 变量 `NCCL_P2P_DISABLE`、`NCCL_IB_DISABLE` 默认沿用原节点的值 `1`，其他拓扑可通过同名环境变量覆盖。部署前先核对导出的模型键名及 MTP 权重，再按[推理说明](../docs/infra.md)加载。
