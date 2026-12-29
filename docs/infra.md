# 单卡推理与缓存

桌面代理相邻两轮往往只多一张截图。SASH 保持历史消息前缀稳定，便于服务端复用已计算的上下文。FastMM 另行复用相同截图的 CPU 预处理结果。MTP 则在生成动作文本时尝试一次预测多个 token。三者作用于不同阶段。

## 启动本地服务

[FeiYing-9B-Demo](model-card.md) 采用 V3 第 418 步权重，在 Qwen3.5-9B 上微调，导出后补齐了基座的 15 个 MTP 张量。权重需单独准备。

示例通过 `--model` 指定 `./models/FeiYing-9B-Demo`。为兼容已有部署，省略此参数时启动器仍读取原目录 `./models/FeiYing-9B`，无需移动已有文件。

从仓库根目录预览命令。此操作只用 Python 标准库，无需 GPU、权重或 SGLang，也不会下载文件。

```bash
python infra/serve.py --model ./models/FeiYing-9B-Demo --dry-run
```

启动时先按[固定版本清单](../infra/ckpt418.json)核验 14 个文件的 SHA-256，包括 4 个微调分片、1 个 MTP 分片、权重索引及模型和分词配置。每次核验会读取约 19.3 GB。文件缺失或内容不符时停止。更换存放位置可以加 `--model PATH`，仍会核验第 418 步的清单。以下命令只核验文件，既不加载模型也不启动服务。

```bash
python infra/serve.py --model ./models/FeiYing-9B-Demo --verify-only
```

推理使用独立的 Linux GPU 环境，每个实例用一张 RTX 4090。下面是历史 Chrome23 环境的关键版本，未包含编译器、CUDA 库及所有传递依赖。脚本固定检查 SGLang 版本。

| 组件 | 记录版本 |
| --- | --- |
| Python | 3.12.13 |
| PyTorch / Triton | 2.9.1 / 3.5.1 |
| SGLang | 0.5.10.post1 |
| FlashInfer Python | 0.6.7.post3 |
| Transformers | 5.3.0 |

```bash
python -m pip install 'sglang==0.5.10.post1' 'flashinfer-python==0.6.7.post3' \
  'torch==2.9.1' 'triton==3.5.1' 'transformers==5.3.0' safetensors pillow numpy
CUDA_VISIBLE_DEVICES=0 python infra/serve.py --model ./models/FeiYing-9B-Demo
```

启动后，在另一个终端运行 `curl -fsS http://127.0.0.1:30000/v1/models`。客户端使用 `http://127.0.0.1:30000/v1` 和模型别名 `feiying`。服务仅监听本机，运行时设置 `HF_HUB_OFFLINE=1`。已在参考权重目录核验 14 个文件，并在 CPU 上测试启动参数、权重转换和图像缓存。新版启动脚本尚未在全新 GPU 环境中复跑。

### 默认推理参数与对照开关

默认配置对应 Arena 的 8K 上下文。单卡 TP 1，FP8 权重量化、BF16 计算、最多 2 个运行请求、总 token 上限 16,384。沿用 SGLang 的 Radix 前缀缓存并启用命中统计。FastMM 通过临时副本加载，启动前请检查下文的共享内存要求。

| 功能 | 默认配置 | 修改方式 |
| --- | --- | --- |
| 上下文 | 8192 tokens | `--context-length 12288` 可切换到历史 Chrome23 窗口 |
| 计算后端与 MTP | FlashInfer Mamba、NEXTN 3 步、top-k 1、4 个 draft tokens | `--no-optimized` 切到 Triton Mamba 并停用 MTP |
| 图片预处理 | 启用 FastMM | `--no-fast-mm` 使用原处理器 |

仍支持显式传入 `--optimized --fast-mm`。服务日志可能把 NEXTN 记为 EAGLE。确认 MTP 生效时还应检查权重加载记录和推测接受长度。

若要用自备的其他模型进行对照，显式指定 `--model PATH --custom-model`。该选项跳过固定版本的摘要匹配。开启 MTP 时仍会检查 safetensors 索引或单文件中是否列有 `mtp.*` 键，未验证自备模型与推理后端的完整兼容性。例如使用原始 Qwen3.5-9B 并关闭两项优化，可以执行下面的命令。请先停止同端口的旧服务，或改用空闲设备和端口。

```bash
CUDA_VISIBLE_DEVICES=0 python infra/serve.py \
  --model ./models/Qwen3.5-9B --custom-model --no-optimized --no-fast-mm
```

## 为 SFT 权重补齐 MTP

FeiYing-9B-Demo 已含 MTP，无需执行此步骤。仅在自备完整模型的 SFT 导出遗漏 `mtp.*` 时执行。此工具适用于基座与 SFT 使用相同 tokenizer、词表和模型配置的 Qwen3.5 稠密模型，不接受 LoRA 增量或未合并的 ZeRO 分片。

```bash
python infra/prepare_checkpoint.py --base ./models/Qwen3.5-9B \
  --sft ./checkpoints/full-sft --out ./models/feiying-with-mtp
CUDA_VISIBLE_DEVICES=0 python infra/serve.py \
  --model ./models/feiying-with-mtp --custom-model
```

转换在 CPU 上按 safetensors 分片进行。它去除部分 ms-swift 导出中的重复语言模型前缀，核对非 MTP 键集合、张量形状及有限值，然后从同源基座补齐 MTP 和处理器配置。MTP 权重来自基座，未随此次 SFT 更新。输出目录必须全新且位于两个输入目录之外。预留一份完整模型的磁盘空间。失败时可能留下不完整目录，换新路径重试。成功后会最后写入 `model.safetensors.index.json`。

## FastMM 的适用范围

[实现](../infra/fast_mm.py) 按输入字节或 base64 内容计算摘要，在 CPU 上对新图片进行切块和 BF16 归一化，以 LRU 管理最多 128 张图。进程间传递共享内存文件的位置和形状，使用时再加载张量。服务日志中的 `SCUA_FAST_MM_CACHE` 命中数反映图片预处理复用，和模型报告的 `cached_tokens` 分开统计。

- 仅处理指定 Qwen3.5 视觉配置下的 RGB 画面，每次至多 8 张，支持 1024×576 和 1024×640。其他尺寸、音视频或不支持的输入格式走原处理器。只建议在本地、可信、低并发请求上试用。
- 使用 Linux `/dev/shm`。按最大支持分辨率和 128 项估算，单个缓存可占约 960 MiB，需额外留出临时写入空间。用 `df -h /dev/shm` 检查容量。共享内存保存可还原的图像特征，请按截图对待。
- 启动器在临时目录复制当前环境中的 SGLang，并向图像预处理和设备搬运函数插入调用。原安装文件保持不变。请使用未打过补丁的 0.5.10.post1。常规退出会清理该副本和本次共享内存目录，强制终止后应检查残留。
- 公开版采用临时副本，历史评测采用安装目录补丁。若出现签名不匹配、共享内存不足或输出异常，加上 `--no-fast-mm`。对比时检查同一图片对应的图像 token 数、实际命中记录、任务终态和整程耗时。

## 如何判断收益

历史 Chrome23 在相同原始 Qwen3.5-9B 和 Harness 上切换整组 Infra 后，七场景平均耗时从 58.85 秒变为 56.47 秒，节省 4.1%。三次重复合计的复核检查点从 59/69 降至 49/69，平均模型调用次数从 64.0 增至 77.3。轨迹发生了变化，无法据此给 FastMM 或 MTP 分别分配加速倍数。换用 V3 checkpoint 后的提升另算。

从仓库根目录运行离线检查。默认测试启动参数、版本核验逻辑和插入点，安装 torch、safetensors、numpy 和 Pillow 后还会跑合成的小权重转换与图像缓存测试。测试未加载真实 9B 权重，也不覆盖 SGLang 的 GPU 执行。

```bash
python -B -m unittest discover -s infra -p 'test_*.py' -v
```
