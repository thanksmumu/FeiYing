# Training data pipeline and sources

[简体中文](data.md) · **English** · [Project home](../README.en.md)

## Data pipeline

A user asks FeiYing to turn the bars blue and save the chart. Before the save completes, the user says, “Actually, make them green.” The bars are already blue. FeiYing uses SASH to reconstruct the screen and the actions that ran, skips the interrupted save command and uses the click on green as the training target.

![Three data sources feed Qwen3.5-9B fine-tuning. The example keeps the executed click as context, skips the interrupted save and represents the click on green using an element ID or coordinates.](../assets/feiying-data-en.png)

The screenshots come from the [local chart example](../examples/chart.py). A script supplies the model output and the user's correction. Chromium performs the clicks and saves the chart.

<a name="sources-and-counts"></a>

## Data sources

| Source | Content |
| --- | --- |
| Web and real-time tasks | A teacher model performed tasks in controlled environments. We verified **1,031 interaction traces** covering multi-step actions, waiting and mid-task corrections. |
| [ShowUI-desktop](https://huggingface.co/datasets/showlab/ShowUI-desktop) and [Wave-UI](https://huggingface.co/datasets/agentsea/wave-ui) | We curated **3,394 GUI grounding training examples** from public annotations to teach the model to locate controls and correct missed clicks. |
| Multimodal replay | We selected **917 replay training examples** from an existing collection covering visual questions, charts, OCR and diagram interpretation. |

We counted accepted traces before splitting them into training and validation sets. Accepted runs of the same task in different batches count separately. A trace can yield multiple training examples, so the three counts cannot be added together. We grouped replay examples by their existing source labels and have yet to verify each item's original source.

Some Wave-UI source labels refer to Mind2Web test splits and ScreenSpot. Evaluations on these benchmarks should account for possible image overlap. A ScreenSpot label alone does not establish overlap with ScreenSpot-Pro.

This repository includes the pipeline diagrams and source notes. It excludes data preparation scripts and training data.

[Run the Chromium example (中文)](harness.md#在-chromium-里看一次) · [Fine-tune on your own data (中文)](../training/README.md)
