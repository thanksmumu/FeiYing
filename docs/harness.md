# 一次改口如何改变下一步动作

> “把图里的柱子换成蓝色，保存一下。等一下，还是改成绿色。”

假设模型已经点了蓝色，正在输出点击“保存”的指令。飞影保留已发生的点击，丢弃未提交的指令，重新获取当前画面，把新要求放进下一轮输入。模型需要在蓝色预览的基础上改选绿色，再点击保存。若蓝色已经提交，应用是否支持撤销取决于页面本身。

## 在 Chromium 里看一次

从仓库根目录按 [README](../README.md) 安装，运行以下命令。录制时请使用新的轨迹文件名。

```bash
python examples/chart.py --headed --record work/chart.jsonl
```

[示例页面](../examples/chart.html) 只在浏览器内存中提供服务。[测试驱动](../examples/chart.py) 给出确定的文本流，第一轮返回完整的 `CLICK e1` 和一条只写到 `CLICK e` 的保存动作。新指令和剩余文本同时就绪时，用户事件优先。测试独立读取页面的操作记录，要求恰好为 `Blue → Green → Saved Green`，并检查输出区域的最终文字。这个测试使用真实 Chromium、脚本化模型输出与文本改口，无需语音或推理服务。

`--record` 保存逐轮日志和截图，便于核对中断发生时哪些动作已经执行。省略这个参数即可只运行示例。参见[数据构造流程中的改口示例](data.md#数据构造流程)。

## 运行时分工

| 组件 | 输入与决策 | 可定位的入口 |
| --- | --- | --- |
| 感知 | CDP 持续推送 JPEG，保留最新帧。检查动作后的时间戳，必要时主动取图。32 × 20 灰度缩略图用于判断画面变化 | [CdpStreamBrowser.observe](../src/stream_cua/cdp_browser.py) |
| 记忆 | 任务和上层笔记组成稳定前缀。最近窗口追加屏幕、页面摘要、用户更新和执行回执 | [WebSashV3](../src/stream_cua/sash_v3.py) |
| 生成 | 通过兼容 Chat Completions 的 SSE 读取文本增量。完整一行到达后解析，正常结束才处理没有换行的尾部 | [客户端](../src/stream_cua/model_client.py) · [动作协议](../src/stream_cua/protocol.py) |
| 派发 | 一轮默认最多三个动作。连续动作前检查 URL、新弹窗和大幅视觉变化。发生变化或执行失败就停止这一组 | [StreamCuaRunner.run](../src/stream_cua/runner.py) |
| 抢占 | 同时监听模型输出和用户更新队列，派发前再次检查。更新可打断等待或未完成的输出，并触发下一轮观察 | [InterruptibleStream](../src/stream_cua/stream_control.py) |

浏览器动作按顺序执行。推理服务可以继续生成后续内容，但新截图在**下一次**模型请求时进入上下文。实时推帧不等于模型看过全部中间帧。长按、输入等已经派发的 Web 操作可能先完成。这里没有事务回滚或对修改意图的可靠分类器。

### 什么时候继续，什么时候停

1. 同一页面上，填入姓名和邮箱可以共用一次模型调用。新页面、未知弹窗或相对轮首画面的大幅变化会让后续动作失效。默认视觉阈值为归一化平均灰度差 0.14，细小变化可能漏检。
2. 动作结束后，检测到画面变化并安静约 70 ms 即可向前推进，一般最多等 350 ms。默认启用 `fast_action_settle`，仅含输入、选项或滚动的动作组采用 30 / 80 ms。加载页面仍可由模型显式请求 `WAIT`。
3. 连续动作后输出的 `DONE` 会延后，要求重新观察。重复动作和两到三步循环会触发重新评估提示。模型输出 `DONE` 只代表它声明结束。任务正确性应由独立的界面终态、事件或后端检查判定。

### 动作协议

```text
NOTE: Total excludes shipping.
CLICK e4
TYPE "keyboard"
KEY Enter
```

| 类别 | 格式 | 注意事项 |
| --- | --- | --- |
| 位置 | `CLICK e4`、`DBLCLICK 430 250`、`DRAG 90 90 800 810` | 引用来自当前观测。x、y 分别按宽高归一化到 0 至 1000 |
| 输入 | `TYPE e4 "text"`、`TYPE "text"`、`SELECT e7 "Green"` | 带引用的 TYPE 先聚焦并替换已有内容。无引用时向当前焦点输入。SELECT 依赖 DOM |
| 浏览 | `KEY Control+a`、`SCROLL down 500`、`BACK`、`GOTO https://example.org` | 滚动距离用像素。模型发起的 GOTO 只接受 HTTP(S) |
| 记忆与结束 | `NOTE: ...`、`THINK: ...`、`WAIT 250`、`DONE "Saved"` | NOTE 写短事实，THINK 可写简短判断。WAIT 的单位是毫秒 |

`--pixels` 关闭给模型的元素列表和基于引用的动作。Web 适配器仍使用 URL、标题、滚动位置、加载与弹窗状态。这个选项不等同于严格禁止读取 DOM 的评测环境。可选 [EBNF](../src/stream_cua/protocol_grammar.py) 只约束输出语法，不能保证目标位置正确。

### Web SASH V3 如何保留上下文

`StreamCuaRunner(browser, model)` 默认使用 Web SASH V3，每轮生成上限为 192 个 token。窗口内向末尾追加历史。切换窗口后，前缀分开保留用户更新、未确认语音、模型笔记与实际派发记录，下一轮恢复完整可见元素表。`SENT` 只表示动作发出，模型仍需在后续画面核对结果。

- 普通文本按顺序追加。比如用户先改颜色再改标题，两个要求都会进入历史。明确字段可用 `[SET color] 绿色` 更新颜色，`[DROP color]` 取消，`[RESET] 修改图例` 切换目标。自然语言冲突由模型判断。
- `[DRAFT speech]` 表示语音草稿。`[SET speech]` 确认终稿。未确认语音与被用户抢占的轮次不会把新的模型笔记写入长期记忆。草稿会提醒模型等待确认，执行器没有强制暂停全部操作。
- 最多暂存 8 张历史截图。模型可以单独输出 `NOTE: RECALL 2`，请求第 2 步执行前的截图。召回图占用 6 个图像位置中的 1 个，当前屏幕始终放在最后。若该步没有留存，会提示模型使用当前画面。运行 `python examples/chart.py --check-recall` 可用短窗口验证这一流程。
- 实验性自主纠错默认关闭。加 `--recovery` 或传入 `enable_recovery=True` 后，检测到重复动作组会强制重新观察。屏幕和可见控件都没有明显变化时，要求模型重新定位并暂缓派发完全相同的提案。多次重试仍可能耗尽步数。用 `python examples/recovery.py` 可在受控页面核对两种行为。
- 若只对照旧记忆，运行 `python examples/live.py --no-sash-v3`，或传入 `sash_v3=False`。恢复早期 Web 入口的生成和等待参数还需传入 `max_tokens=1024, fast_action_settle=False`。

本地服务可在浏览器等待期间对新前缀发起一次 `max_tokens=1` 的预填充。日志里的 `sash_prefix_hit_rate` 衡量消息前缀是否保持一致，真实的 KV 缓存使用量要看服务端上报的 `cached_tokens`。服务未上报的轮次应标为未知。

## 接自己的模型和语音输入

按[推理说明](infra.md)准备模型服务，默认别名为 `feiying`。在安装了浏览器依赖的环境中运行下列任一命令。第一条直接操作本地柱状图，第二条用于自己已启动的测试站点。

```bash
python examples/live.py --headed --record work/live.jsonl
python examples/live.py --url http://127.0.0.1:8080/ --task 'Locate the search box' --max-steps 8
```

通过 `--base-url` 和 `--model` 指定其他兼容的多模态服务。通用服务可加 `--generic` 省略 Qwen 模板参数。仅在需要时设置 `FEIYING_API_KEY`。截图和页面内容会发给所选服务，调试用 `--hud` 会把指令显示在页面上并可能影响截图。请使用受控站点、虚构信息和独立浏览器环境，避免在真实账户或可产生不可逆操作的页面运行。新建浏览器上下文不提供网络隔离。

**已有 ASR** 可以直接往队列写入修正后的文本，时间戳使用同一进程的单调时钟。示例中的队列由模型运行协程与输入回调共享。

```python
import asyncio
import time

async def run_with_updates(runner, goal, url, subscribe):
    updates = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def on_text(text):
        if text.strip():
            loop.call_soon_threadsafe(updates.put_nowait, (time.perf_counter(), text.strip()))

    unsubscribe = subscribe(on_text)
    try:
        return await runner.run(goal, start_url=url, interrupt_queue=updates)
    finally:
        unsubscribe()
```

**可选本地 Qwen3-ASR** 使用单独的 GPU 环境，准备兼容的 qwen-asr、vLLM、FastAPI、Uvicorn、NumPy 与本地权重。服务端和客户端分别执行以下命令。

```bash
# 服务端，一次只接一个客户端
python examples/asr_server.py --model ./models/Qwen3-ASR-1.7B

# 浏览器客户端，读入自备的“还是改成绿色并保存”语音
python examples/live.py --wav work/correction.wav --headed --record work/voice.jsonl
```

WAV 为 16 kHz、单声道、16 位 PCM，从任务开始按原速分块送入 ASR。示例使用单段录音，发生变化的非空草稿会进入抢占队列。终稿即使文字没变也会再确认一次。若草稿之后收到空终稿，则发送 `[DROP speech]` 撤销草稿。原地重复、无关语气词和半句都可能造成误抢占。模型过早输出 DONE 时录音可能没有播送完。该入口演示接口衔接，不含麦克风采集、VAD、Arena 专用控制器和语义过滤。运行 `python tools/check_live.py` 可用模拟服务检查音频分块、草稿和终稿、SSE 请求及缓存预热。未重测 GPU 语音端到端性能。

## 与历史实验版本的差异

这里使用更新后的 Web Runner。公开整理时还加入了非法 CLICK 参数检查、动作失败停止后续派发、主页面导航时清空历史视觉指纹、窗口切换后恢复完整 DOM，以及用户输入唤醒 WAIT。轨迹引用相对截图路径，遇到同名文件会拒绝覆盖。旧版[消融表](results.md)用于记录当时的表现。
