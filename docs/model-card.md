---
model_name: FeiYing-9B-Demo
base_model: Qwen/Qwen3.5-9B
base_model_relation: finetune
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - computer-use
  - gui-agent
  - multimodal
  - safetensors
  - qwen3_5
---

<p align="center"><img src="../assets/feiying.svg" alt="FeiYing" width="310"></p>

# FeiYing-9B-Demo · 飞影

**FeiYing-9B-Demo** is a demonstration model fine-tuned from Qwen3.5-9B. We built this research preview to test low-latency, interruptible browser control on a single RTX 4090 with the [FeiYing runtime](https://github.com/thanksmumu/FeiYing).

The model proposes short sequences of browser actions. Given a screenshot, a user goal and optional recent context, it emits line-oriented commands such as `CLICK 500 450`, `TYPE "green"` and `KEY Enter`. Coordinates are normalized independently along each axis to 0–1000.

If a user changes a request while the model is working, the FeiYing runtime can stop dispatching pending actions and send a fresh observation with the correction. Audio recognition, interruption handling, browser control and memory management run **outside the model**. This checkpoint takes images and text.

## Self-reported results on public benchmarks

On Studio and Courier, FeiYing scored above the published results for both Open-Skydive and Freefall. Across the same 12 tasks, FeiYing averaged **230.8**, compared with **235.0** for Open-Skydive and **217.1** for Freefall. These results come from separate evaluations. We have not submitted FeiYing to the official leaderboards.

| Benchmark | Task | Result | Breakdown |
| --- | --- | ---: | --- |
| OSWorld-G | Locate desktop controls (510-item subset) | **71.37%** | 364/510 targets hit |
| ScreenSpot-Pro | Locate controls in professional software | **49.15%** | 777/1,581 targets hit |
| Skydive-Arena · Studio | Co-edit a poster as spoken instructions change | **774/1,000** | 4/5 levels passed |
| Skydive-Arena · Courier | Track orders through seat changes and spoken revisions | **736/1,000** | 2/5 levels passed |
| Skydive-Arena · Mean | All valid tasks, weighted equally | **230.8/1,000** | 12/13 valid under the original setup |

![FeiYing and reference scores for two Arena tasks, the matched 12-task mean, ScreenSpot-Pro and a local 510-target OSWorld-G subset.](../assets/feiying-benchmarks.png)

Blue marks FeiYing, green the local Qwen3.5-9B base model and gray published results. On ScreenSpot-Pro, FeiYing’s **49.15%** exceeds Operator and both resized GPT-5 entries but trails Seed-1.5-VL. Prompts and image processing vary across reports. [Chart data (CSV)](../results/benchmarks.csv)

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

## Checkpoint

| Field | Value |
| --- | --- |
| Base | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Version | V3, optimizer step 418 |
| Fine-tuning | ms-swift SFT, language model and visual aligner updated, vision backbone frozen |
| Schedule | One epoch, effective batch size 48, peak learning rate 2e-6 |
| Files | Four main safetensors shards and one base-model MTP shard |
| Precision | BF16 with selected FP32 tensors. FP8 was used at serving time. |

The checkpoint is a standalone model. It includes the original 15 MTP tensors from Qwen3.5-9B for compatible inference engines. They were restored after SFT and did not receive training updates. The model index covers 775 tensors. No remote model code is required.

## Try a single decision

The example below prints proposed actions. It does not open a browser or execute the commands. Use a local snapshot directory and a screenshot you are authorized to process. The checkpoint and processor were load-checked with Transformers 5.3.0.

```python
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
import torch

path = "./models/FeiYing-9B-Demo"
processor = AutoProcessor.from_pretrained(path, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(
    path, dtype="auto", local_files_only=True
).eval()
if torch.cuda.is_available():
    model.to("cuda")

messages = [
    {"role": "system", "content": [{"type": "text", "text": (
        "You are a real-time Web Agent. Output only compact directives, one per line. "
        "Use CLICK x y with coordinates normalized to 0..1000, TYPE \"text\", "
        "KEY Enter, WAIT 250 or DONE \"answer\". Inspect the result before DONE."
    )}]},
    {"role": "user", "content": [{"type":"text", "text":"Task: Find and click the green color button."}]},
    {"role": "assistant", "content": [{"type":"text", "text":"Understood."}]},
    {"role": "user", "content": [
        {"type": "text", "text": "[Step 1 | dom=pixel]\nUse normalized coordinates."},
        {"type": "image"},
    ]},
]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
image = Image.open("screen.png").convert("RGB")
batch = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
with torch.inference_mode():
    ids = model.generate(**batch, do_sample=False, max_new_tokens=64)
print(processor.decode(ids[0, batch.input_ids.shape[1]:], skip_special_tokens=True))
```

## Training data

We collected **1,031 verified interaction traces** using a teacher model in controlled web and real-time environments. We curated **3,394 GUI grounding training examples** from [ShowUI-desktop](https://huggingface.co/datasets/showlab/ShowUI-desktop) and [Wave-UI](https://huggingface.co/datasets/agentsea/wave-ui) and selected **917 multimodal replay training examples** from an existing collection.

We counted traces before splitting them into training and validation sets. Each trace can yield multiple examples. See the [data pipeline and source notes](data.en.md).

## Limitations and use

On unfamiliar interfaces and longer tasks, the agent can misread a screen, repeat an action, miscalculate a total or miss a correction. A generated DONE does not verify success. Use isolated test sites and independent state checks. Require explicit human confirmation for consequential submissions. Keep sensitive screenshots, credentials and private user text out of traces.

## License

The [FeiYing code](../LICENSE) and [FeiYing-9B-Demo weights](https://huggingface.co/Mumuthanks/FeiYing-9B-Demo/blob/main/LICENSE) are released under the Apache License 2.0. We fine-tuned [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and restored the original MTP tensors after training. The base model is also licensed under [Apache-2.0](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/LICENSE).

Third-party datasets retain their own terms. No source datasets or training trajectories are distributed here.
