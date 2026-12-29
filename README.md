<p align="center"><img src="assets/feiying.svg" alt="FeiYing" width="310"></p>

**简体中文** · [English](README.en.md) · [🤗 Hugging Face 模型权重](https://huggingface.co/Mumuthanks/FeiYing-9B-Demo) · [Apache-2.0](LICENSE)

# 飞影 FeiYing · 实时浏览器智能体

> “把柱状图换成蓝色，保存一下……等一下，还是绿色。”

飞影让视觉语言模型在 Chromium 里边生成、边操作。用户改口时，执行器可以丢弃还没发出的动作，让模型根据当前画面继续。浏览器端也可连接支持多模态流式输出的兼容服务。

[**FeiYing-9B-Demo**](docs/model-card.md) 是我们基于 Qwen3.5-9B 微调的演示模型，用于验证单张 RTX 4090 上的低延迟浏览器操作和中途改口。模型根据截图和文字提出动作，飞影负责执行、记忆和打断。这是研究预览版，在陌生界面和长流程任务上仍可能重复操作或遗漏新要求。

[快速上手](#快速上手) · [Harness](docs/harness.md) · [数据构造](docs/data.md) · [推理 Infra](docs/infra.md) · [训练](training/README.md) · [实验结果](docs/results.md)

## 公开基准自测

飞影在海报协作（Studio）和订单变更（Courier）两项上均高于 Open-Skydive 和 Freefall 的公开成绩。看相同 12 项的均分，飞影为 **230.8**，Open-Skydive 为 **235.0**，Freefall 为 **217.1**。这些是不同团队的系统评测，飞影的自测成绩未提交官方榜单。

| 基准 | 评测内容 | 结果 | 明细 |
| --- | --- | ---: | --- |
| OSWorld-G | 桌面控件定位（510 题子集） | **71.37%** | 命中 364/510 题 |
| ScreenSpot-Pro | 专业软件界面定位 | **49.15%** | 命中 777/1,581 题 |
| Skydive-Arena · Studio | 协作编辑海报，按语音修改方案 | **774/1,000** | 通过 4/5 关 |
| Skydive-Arena · Courier | 记住订单，跟进换座和口头变更 | **736/1,000** | 通过 2/5 关 |
| Skydive-Arena · 均分 | 原配置下有效任务等权计分 | **230.8/1,000** | 13 项中有 12 项有效 |

![飞影和公开系统的同项对比。Arena 两个精选分项和 12 项均分、ScreenSpot-Pro 点击准确率、OSWorld-G 510 题本地结果。](assets/feiying-benchmarks.png)

蓝色为飞影自测，绿色为本地 Qwen3.5-9B 基座，灰色来自公开报告。ScreenSpot-Pro 上，飞影的 **49.15%** 高于 Operator 和缩放输入的 GPT-5 两项记录，低于 Seed-1.5-VL。各报告的提示和图像处理不同。[图表数据 CSV](results/benchmarks.csv)

<details>
<summary>对照来源、评分方法、Arena 全部 13 个分项与补测说明</summary>

**对照来源**　按 [Skydive-Arena 逐项表](https://github.com/MiG-NJU/MiniSkydive/blob/dcd095abbcc23d3f35b64e15087e6e940232bda9/skydive-arena/README.md#per-task-leaderboard-1000-point-programmatic-scale) 重算每个系统除 *That* 外 12 项的算术平均，保留零分。图中 ScreenSpot-Pro 的 Claude Opus 5.5、GPT-6.1 Sol 和 Gemini 4 Argon 来自 [NorthCUA 表 6](https://arxiv.org/html/2611.02102v1#S6.T6)，Operator 来自 [Jedi 评测](https://osworld-grounding.github.io/)，其余外部结果选自 [ScreenSpot-Pro 榜单](https://gui-agent.github.io/grounding-leaderboard/)（[数据快照](https://github.com/gui-agent/grounding-leaderboard/blob/6b9262b785f66f5ba12ad4627dc36bbdfe874374/results/screenspot_pro.json)）。两项定位的本地对照使用相同提示和最大输入宽度。

**截图定位**　每题输入一张最大宽度为 1,920 像素的截图和目标描述，使用专用定位提示，按预测点是否落入目标框逐题计分。[OSWorld-G 原版](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json) 共 564 题，本地只评估有可见目标的 510 题，排除 54 道拒答题。优先使用 `mimo_bbox`，40 个多边形目标也按矩形判定。ScreenSpot-Pro 的文字目标命中 611/977，图标命中 166/604。历史记录保留了 V3 服务名，未记录权重哈希，无法据此独立核对当时加载的权重与本次发布文件是否完全相同。

**实时交互**　[Skydive-Arena](https://github.com/MiG-NJU/MiniSkydive/tree/dcd095abbcc23d3f35b64e15087e6e940232bda9/skydive-arena) 使用第 418 步权重和独立的 Arena 适配器。模型根据截图和任务指令操作键鼠，语音任务另用一张 GPU 运行 Qwen3-ASR-1.7B。Studio 和 Courier 是精选分项。各项采用环境导出的千分制得分，通关数另计。

| 类别 | 各项得分 |
| --- | --- |
| 动态视觉 | Cups 284 · Penguin 138 |
| 视听协调 | That 133（补测） · Chorus 0 · Foley 35 |
| 实时协作 | Stop 318 · Studio 774 |
| 长程记忆 | Courier 736 · Festival 9 |
| 综合任务 | Duet 6 · Desk 413 · Mask 57 · Robot 0 |

在 *That* 中，模型误点了静音按钮，原场次作废。补测时每次观察都加了静音提醒。计入这次补测后，13 项均分为 **223.3/1,000**，仅供参考。两种均分都保留了有效的零分。

</details>

## 默认版本

默认配置将演示模型与 Web SASH V3 配合使用。权重和浏览器记忆模块可以独立配置。训练入口仍从 Qwen3.5-9B 基座开始。

| 组件 | 默认设置 |
| --- | --- |
| 模型 | FeiYing-9B-Demo，V3 SFT 第 418 步，已补齐基座 MTP 张量。单独准备[清单](infra/ckpt418.json)对应的权重 |
| 浏览器 | Web SASH V3，6 个图像位置，每轮最多生成 192 个 token、派发 3 个动作。开启流式派发和快速等待 |
| 语音 | 接入时使用转写草稿和终稿抢占。示例支持单段 WAV 或外部文本队列 |
| 循环处理 | 保留循环提醒。实验性自主纠错默认关闭，可用 `--recovery` 单独开启 |
| 推理 | 单卡 FP8、8K 上下文、KV 前缀缓存、FlashInfer Mamba、MTP 和 FastMM |

## 三部分如何配合

| 入口 | 解决的问题 | 仓库内容 |
| --- | --- | --- |
| [Harness](docs/harness.md) | 哪些动作可以连续做，什么时候必须停下来重新看？ | CDP 推帧、页面变化检测、逐行执行、用户抢占、SASH V3 记忆与历史帧召回 |
| [数据构造](docs/data.md) | 用户中途改口时，哪些动作应当用于训练？ | 数据流程图与来源说明 |
| [推理 Infra](docs/infra.md) | 相邻两轮重复出现的图像和上下文，哪些计算可以复用？ | SGLang 单卡服务、前缀复用、FastMM 预处理缓存、FlashInfer Mamba、MTP 推测解码 |

三部分共享同一套[动作协议](src/stream_cua/protocol.py)。例如先输出 `CLICK e2` 再输出 `CLICK e3`，前者选中绿色，后者保存。执行器在每次派发前检查是否有新要求。离线构造样本时，半条旧指令不会成为正确答案。

## 训练数据

我们用教师模型在受控网页和实时交互环境中采集了 **1,031 条通过验收的操作轨迹**，从 [ShowUI-desktop](https://huggingface.co/datasets/showlab/ShowUI-desktop) 和 [Wave-UI](https://huggingface.co/datasets/agentsea/wave-ui) 清洗得到 **3,394 条 GUI 定位训练样本**，并从已有数据中筛选了 **917 条多模态回放训练样本**。

[![三路数据共同微调飞影。交互轨迹用于学习中途改口，界面标注用于定位和纠偏，多模态回放保留图文问答。](assets/feiying-overview.png)](docs/data.md)

[数据构造流程](docs/data.md#数据构造流程) · [数据来源](docs/data.md#数据来源)

## 快速上手

建议在仓库根目录使用 Python 3.12。浏览器客户端只需要 Playwright、Pillow 和 HTTPX。已有本机 Chrome 或 Chromium 时可以跳过浏览器下载，也可设置 `CHROME_EXECUTABLE_PATH`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m playwright install chromium
python examples/chart.py --record work/chart.jsonl
```

看到 `['Blue', 'Green', 'Saved Green']` 即表示浏览器先切换预览，最终只保存绿色。加 `--headed` 可看浏览器窗口。这个例子用脚本输入模型文本和用户改口，实际点击、截图和最终检查在本地 Chromium 完成。

### 连接真实模型

以下示例将 FeiYing-9B-Demo 权重放在 `./models/FeiYing-9B-Demo/`。如果已有本地权重，把 `--model` 改为实际路径即可。服务启动前会按清单读取并核验全部 14 份模型文件，约 19.3 GB。也可以只运行 `python infra/serve.py --model ./models/FeiYing-9B-Demo --verify-only` 核验本地权重。未准备权重时可以先运行离线示例和配置预览。

```bash
# 查看服务配置，无需 GPU
python infra/serve.py --model ./models/FeiYing-9B-Demo --dry-run

# 在另一个已配置好依赖的 GPU 环境中启动服务
CUDA_VISIBLE_DEVICES=0 python infra/serve.py --model ./models/FeiYing-9B-Demo

# 在浏览器环境中运行，默认访问本地柱状图
python examples/live.py --headed
```

详细步骤见[推理环境](docs/infra.md)和[接入语音](docs/harness.md)。默认模型接口为 `http://127.0.0.1:30000/v1`，服务名为 `feiying`。指定外部接口会将任务、画面和页面信息发往该服务。仅在获准操作的测试环境运行。轨迹与截图默认不记录，显式传入 `--record` 时请注意保护文件。

### 一次性检查

```bash
python tools/check.py --browser
```

该命令运行单元测试，预览训练和推理配置，并复算历史结果。浏览器检查覆盖改口、历史帧召回、纠错开关和本地模拟 ASR、SSE 与前缀预热。去掉 `--browser` 可以跳过浏览器启动。未安装 PyTorch 等可选依赖时会跳过两项张量测试。检查不会下载权重、训练模型或启动推理服务。

## 历史实验记录

下表记录更换 Web SASH V3 之前的历史版本，最后一行的 V3 指后训练权重。自建 Chrome23 包含 7 个本地网页场景，每轮 23 项检查，共重复 3 次。每个推理实例使用一张 RTX 4090。表内是每轮七场合计耗时的均值以及三轮合计通过数。

| 依次加入 | 七场耗时 | 逐步加速 | 检查点 | 全通过场次 |
| --- | ---: | ---: | ---: | ---: |
| 串行 Qwen3.5-9B | 112.05 s | — | 61/69 | 14/21 |
| ＋流式 Harness | 58.85 s | 1.90× | 59/69 | 11/21 |
| ＋推理优化 | 56.47 s | 1.04× | 49/69 | 7/21 |
| ＋V3 后训练 | 33.82 s | 1.67× | 61/69 | 14/21 |

历史完整方案相对每步固定等待 800 ms 的重建串行基线加速 **3.31×**。推理优化单独加入时得分下降。三轮样本量小，结论仅限于这套配置和任务。查看[逐场数据和限制](docs/results.md)，或运行 `python results/summarize.py` 复算。公开代码有后续修正，尚未用此版本重跑 GPU 评测。

## 提供范围

仓库提供浏览器运行时与示例、数据流程图与来源说明、训练配置、推理工具及历史结果摘要。请使用自备模型和有权使用的数据。数据构造脚本、原始训练截图、任务环境、第三方数据、教师与裁判服务、V3 权重和 Arena 专用评测器均未随仓库提供。

设计参考了 Lumine 2 的分层记忆思路，以及 MiniSkydive 等实时智能体的流式执行和循环检测。浏览器由 Playwright 驱动，训练使用 ms-swift 和 DeepSpeed，推理使用 SGLang，可选语音服务使用 Qwen3-ASR。

## 许可证

本仓库的[代码](LICENSE)和 [FeiYing-9B-Demo 模型权重](https://huggingface.co/Mumuthanks/FeiYing-9B-Demo/blob/main/LICENSE)均采用 Apache License 2.0。第三方数据集遵循各自的许可条款。
