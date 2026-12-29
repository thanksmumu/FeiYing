<p align="center"><img src="assets/feiying.svg" alt="FeiYing" width="310"></p>

[简体中文](README.md) · **English** · [🤗 Model weights on Hugging Face](https://huggingface.co/Mumuthanks/FeiYing-9B-Demo) · [Apache-2.0](LICENSE)

# FeiYing 飞影 · Real-time browser agent

> “Make the bars blue and save the chart… Wait, make them green.”

FeiYing starts acting in Chromium as soon as a vision-language model finishes generating a command. If you change your mind, the runtime can discard pending actions and show the model the current screen with your correction. The browser client also works with compatible APIs that accept images and stream text.

[**FeiYing-9B-Demo**](docs/model-card.md) is our demonstration model, fine-tuned from Qwen3.5-9B to test low-latency, interruptible browser control on a single RTX 4090. The model proposes actions from screenshots and text. FeiYing handles execution, memory and interruptions. This research preview can repeat actions or miss new instructions on unfamiliar interfaces and longer tasks.

[Quick start](#quick-start) · [Default configuration](#default-configuration) · [Historical results](#historical-results) · [What's included](#whats-included)

[Training data](docs/data.en.md) · [Browser harness (中文)](docs/harness.md) · [Inference (中文)](docs/infra.md) · [Training (中文)](training/README.md) · [Evaluation (中文)](docs/results.md)

## Self-reported results on public benchmarks

On Studio and Courier, FeiYing scored above the published results for both Open-Skydive and Freefall. Across the same 12 tasks, FeiYing averaged **230.8**, compared with **235.0** for Open-Skydive and **217.1** for Freefall. These results come from separate evaluations. We have not submitted FeiYing to the official leaderboards.

| Benchmark | Task | Result | Breakdown |
| --- | --- | ---: | --- |
| OSWorld-G | Locate desktop controls (510-item subset) | **71.37%** | 364/510 targets hit |
| ScreenSpot-Pro | Locate controls in professional software | **49.15%** | 777/1,581 targets hit |
| Skydive-Arena · Studio | Co-edit a poster as spoken instructions change | **774/1,000** | 4/5 levels passed |
| Skydive-Arena · Courier | Track orders through seat changes and spoken revisions | **736/1,000** | 2/5 levels passed |
| Skydive-Arena · Mean | All valid tasks, weighted equally | **230.8/1,000** | 12/13 valid under the original setup |

![FeiYing and reference scores for two Arena tasks, the matched 12-task mean, ScreenSpot-Pro and a local 510-target OSWorld-G subset.](assets/feiying-benchmarks.png)

Blue marks FeiYing, green the local Qwen3.5-9B base model and gray published results. On ScreenSpot-Pro, FeiYing’s **49.15%** exceeds Operator and both resized GPT-5 entries but trails Seed-1.5-VL. Prompts and image processing vary across reports. [Chart data (CSV)](results/benchmarks.csv)

<details>
<summary>Sources, scoring, all 13 Arena tasks and the separate rerun</summary>

**Sources.** We recomputed each system’s mean from the [Skydive-Arena task scores](https://github.com/MiG-NJU/MiniSkydive/blob/dcd095abbcc23d3f35b64e15087e6e940232bda9/skydive-arena/README.md#per-task-leaderboard-1000-point-programmatic-scale), excluding *That* and keeping all valid zeros. For ScreenSpot-Pro, Claude Opus 5.5, GPT-6.1 Sol and Gemini 4 Argon come from [NorthCUA Table 6](https://arxiv.org/html/2611.02102v1#S6.T6), Operator from the [Jedi evaluation](https://osworld-grounding.github.io/), and the remaining external scores from the [ScreenSpot-Pro leaderboard](https://gui-agent.github.io/grounding-leaderboard/) ([snapshot](https://github.com/gui-agent/grounding-leaderboard/blob/6b9262b785f66f5ba12ad4627dc36bbdfe874374/results/screenspot_pro.json)). Both local models used the same grounding prompt and width limit.

**Grounding.** Each example used a single screenshot up to 1,920 pixels wide, a target description and a dedicated grounding prompt. We counted a hit when the predicted point fell inside the target box. Of the 564 [original OSWorld-G items](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json), we evaluated 510 visible targets and excluded 54 refusal cases. We used `mimo_bbox` when available and scored all 40 polygon targets as rectangles. On ScreenSpot-Pro, the model hit 611/977 text targets and 166/604 icons. The historical logs identify the V3 service but omit weight hashes, so we cannot independently verify an exact file match to this release.

**Real-time interaction.** We ran [Skydive-Arena](https://github.com/MiG-NJU/MiniSkydive/tree/dcd095abbcc23d3f35b64e15087e6e940232bda9/skydive-arena) with the step-418 checkpoint and a dedicated Arena adapter. The model used screenshots and task instructions to control the mouse and keyboard. Speech tasks used Qwen3-ASR-1.7B on a separate GPU. Studio and Courier are selected examples. The environment scores each task out of 1,000 and reports level passes separately.

| Category | Task scores |
| --- | --- |
| Dynamic vision | Cups 284 · Penguin 138 |
| Audiovisual coordination | That 133 (rerun) · Chorus 0 · Foley 35 |
| Real-time collaboration | Stop 318 · Studio 774 |
| Long-horizon memory | Courier 736 · Festival 9 |
| Combined tasks | Duet 6 · Desk 413 · Mask 57 · Robot 0 |

The original runs of *That* were invalid because the agent muted the audio. We added a mute warning to every observation for a separate rerun. Including that rerun gives a **13-task mean of 223.3/1,000** for reference. Both means include all valid zero scores.

</details>

## Default configuration

The default configuration pairs the demo checkpoint with Web SASH V3. You can configure the model checkpoint and the browser's memory manager independently. The training script starts from the Qwen3.5-9B base model.

| Component | Default |
| --- | --- |
| Model | FeiYing-9B-Demo V3, supervised fine-tuning step 418, with multi-token prediction (MTP) tensors restored from the base model. Supply the files listed in the [checkpoint manifest](infra/ckpt418.json). |
| Browser | Web SASH V3 with six image slots, streaming execution and shorter waits after supported actions. Each turn allows up to 192 generated tokens and three browser actions. |
| Speech | When connected, both partial and final transcripts can interrupt pending actions. The example accepts a single WAV file. An external service can also send text updates through a queue. |
| Repeated actions | Loop warnings are enabled. Experimental recovery is off by default. Use `--recovery` to enable it. |
| Inference | One GPU, FP8, an 8K context window, KV prefix caching, FlashInfer Mamba, MTP and FastMM. |

## How the components work together

| Component | Question | What the repository covers |
| --- | --- | --- |
| [Browser harness](docs/harness.md) | When can the agent keep acting, and when should it check the screen again? | Chrome DevTools Protocol (CDP) frame streaming, page change detection, line-by-line execution, user interruptions, SASH V3 memory and screenshot recall |
| [Training data](docs/data.en.md) | Which actions should the model learn from when a user changes a request? | Data pipeline diagrams and source notes |
| [Inference](docs/infra.md) | Which computations can the server reuse across turns? | Single-GPU SGLang serving, prefix caching, FastMM image preprocessing cache, FlashInfer Mamba and MTP speculative decoding |

All three components use the same [action protocol](src/stream_cua/protocol.py). In the chart example, `CLICK e2` selects green and `CLICK e3` saves the chart. The runtime checks for new instructions before sending each action. If a correction cuts off a command halfway through, the training pipeline excludes that incomplete command from supervision.

## Training data

We collected **1,031 verified interaction traces** using a teacher model in controlled web and real-time environments. We curated **3,394 GUI grounding training examples** from [ShowUI-desktop](https://huggingface.co/datasets/showlab/ShowUI-desktop) and [Wave-UI](https://huggingface.co/datasets/agentsea/wave-ui) and selected **917 multimodal replay training examples** from an existing collection.

[![Three sources feed FeiYing fine-tuning. Interaction traces teach revised actions, GUI targets teach pointing and recovery, and replay covers visual questions.](assets/feiying-overview.png)](docs/data.en.md)

[Data pipeline](docs/data.en.md#data-pipeline) · [Data sources](docs/data.en.md#data-sources)

## Quick start

Run these commands from the repository root. We recommend Python 3.12. The browser client requires Playwright, Pillow and HTTPX. If Chrome or Chromium is already installed, you can skip the browser download and set `CHROME_EXECUTABLE_PATH` if needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m playwright install chromium
python examples/chart.py --record work/chart.jsonl
```

Look for `['Blue', 'Green', 'Saved Green']`. The browser previews blue, switches to green and saves only the green version. Add `--headed` to watch. The example scripts the model output and the user's correction. Chromium performs the clicks, captures the screenshots and supplies the final page state for verification.

### Connect a model

The examples use `./models/FeiYing-9B-Demo/`. If you already have the checkpoint, pass its current directory to `--model`. At startup, the server reads and verifies all 14 files against the manifest, about 19.3 GB in total. Run `python infra/serve.py --model ./models/FeiYing-9B-Demo --verify-only` to check the files separately. You can run the offline example and preview the server configuration before obtaining the weights.

```bash
# Preview the configuration without a GPU.
python infra/serve.py --model ./models/FeiYing-9B-Demo --dry-run

# Start the server in a separate GPU environment with the serving dependencies installed.
CUDA_VISIBLE_DEVICES=0 python infra/serve.py --model ./models/FeiYing-9B-Demo

# Run the browser client in its own environment. It opens the local chart by default.
python examples/live.py --headed
```

See [inference setup](docs/infra.md) and [speech integration](docs/harness.md) for details. The default endpoint is `http://127.0.0.1:30000/v1` and the model alias is `feiying`. If you use an external endpoint, it receives your task, screenshots and page information. Run the agent only in authorized test environments. The client saves traces and screenshots only when you specify `--record`. Keep those files private.

### Run the checks

```bash
python tools/check.py --browser
```

This runs unit tests, previews training and inference settings and recomputes historical results. Browser checks cover interruptions, screenshot recall and the recovery switch. Local mock services exercise speech recognition (ASR) updates, server-sent events (SSE) and prefix cache warmup.

Omit `--browser` to skip launching Chromium. Two tensor tests are skipped if optional dependencies such as PyTorch are missing. The checks run without downloading weights, training a model or starting an inference server.

## Historical results

These measurements predate Web SASH V3. **V3 in the last row refers to the fine-tuned model weights.** Our Chrome23 suite has seven local web scenarios and 23 checks per run. We ran each configuration three times, with one RTX 4090 per inference instance. Time is the mean total for all seven scenarios. Pass counts cover all three runs.

| Cumulative configuration | Time per run | Speedup vs. previous row | Checks passed | Scenarios passing all checks |
| --- | ---: | ---: | ---: | ---: |
| Sequential Qwen3.5-9B | 112.05 s | — | 61/69 | 14/21 |
| + Streaming harness | 58.85 s | 1.90× | 59/69 | 11/21 |
| + Inference optimizations | 56.47 s | 1.04× | 49/69 | 7/21 |
| + V3 fine-tuned weights | 33.82 s | 1.67× | 61/69 | 14/21 |

The full historical configuration ran **3.31×** as fast as the reconstructed sequential baseline, which waited a fixed 800 ms after each step. Adding inference optimizations alone reduced the number of checks passed. These findings cover three runs on this suite. The browser code has since changed, and we have yet to rerun the GPU evaluation on this release. See the [scenario breakdown and limitations](docs/results.md) or run `python results/summarize.py` to recompute the table.

## What's included

This repository contains the browser runtime, browser examples, data pipeline diagrams and source notes, training configurations, inference tools and historical results. Supply your own model and data you have permission to use. The repository excludes data preparation scripts, raw training screenshots, task environments, third-party datasets, teacher and judge services, V3 weights and the Arena evaluation adapter.

FeiYing draws on Lumine 2 for hierarchical memory and on real-time agents such as MiniSkydive for streaming execution and loop detection. It uses Playwright for browser control, ms-swift and DeepSpeed for training, SGLang for inference and optional Qwen3-ASR for speech recognition.

## License

The code in this repository is licensed under the [Apache License 2.0](LICENSE). This license does not cover the FeiYing-9B-Demo fine-tuned weights or third-party datasets. See the [model card](docs/model-card.md#limitations-and-use) for checkpoint licensing information.
