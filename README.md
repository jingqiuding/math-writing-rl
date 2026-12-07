# Math Writing RL

Can a model make a proof easier to read while preserving what it claims? This project combines **Margin**, an editor for mathematical prose, with an experimental pipeline for post-training language models on paper revisions.

Margin lets an author accept or dismiss individual edits. The research pipeline uses writing preferences to train editors and checks formulas, citations, numbers, and logic-sensitive wording before assigning a style reward. These checks catch specific changes. Assessing mathematical equivalence and readability still requires readers.

## Try Margin

Start the editor from the repository root with Python 3.11 or later.

```bash
PYTHONPATH=src python3 -m mathwriting_rl.polish_app
```

- **Try it offline.** Open **Review** and choose **Try a worked example** to see comments on a greedy matching argument. The example runs without model weights, an account, or a GPU. [Open the review page](http://127.0.0.1:8765/review)
- **Review a paper.** Upload a PDF, LaTeX, Markdown, or text file, check the extracted sections, then run the review with your selected model. Each note links to a passage in the paper. [Open the paper uploader](http://127.0.0.1:8765/review#paper-upload)
- **Polish your own paragraph.** Choose **Cloud model** and enter your provider's **Cloud model ID**, or connect an eligible ChatGPT plan and select a model from its list. To use the fine-tuned OLMo 2 7B editor locally, follow the GGUF and LoRA setup instructions. [Open the cloud model field](http://127.0.0.1:8765/?model=cloud#cloud-model-id) · [Margin setup and usage](docs/margin.md)

## What the editing experiment found

We fine-tuned Qwen3.6-27B on 1,954 theoretical computer science revision pairs using rank-16 QLoRA on one H100. Validation cross-entropy fell from **1.183 to 0.813** on 230 reference revisions.

On 35 held-out papers, deterministic fidelity checks flagged **14 base-model generations and none of the tuned generations**. The tuned model proposed ten changes beyond whitespace. The edit selector returned the original passage on all 35 papers. Whether readers prefer those ten proposed edits remains an open question. These measurements come from supervised fine-tuning. [Experiment and reproduction guide](docs/qwen36-tcs.md) · [Loss curve](docs/qwen36-tcs-loss.png) · [Aggregate results](examples/results/qwen36-tcs.json)

## Read the code

| If you want to understand… | Start here | Then follow it into |
| --- | --- | --- |
| How Margin turns a rewrite into edits you can accept | [Editor request handler](src/mathwriting_rl/polish_app.py) | [Edit checks and source offsets](src/mathwriting_rl/polish_suggestions.py) · [Editor tests](tests/margin/) |
| How human judgments become training examples | [Blinded annotation protocol](docs/annotation.md) | [Adjudication](src/mathwriting_rl/annotations.py) · [Dataset construction](src/mathwriting_rl/datasets.py) |
| How correctness and writing quality enter the reward | [Reward definition](docs/reward.md) | [Fidelity checks](src/mathwriting_rl/fidelity.py) · [Reward implementation](src/mathwriting_rl/rewards.py) |
| How to train or reproduce a run | [End-to-end commands](docs/pipeline.md) | [Training stages](docs/training.md) · [Trainer implementation](src/mathwriting_rl/train.py) · [Stage configs](configs/train/) |

The OpenReview workflow starts with aligned revisions and asks annotators to judge mathematical fidelity and writing preference. It supports SFT, DPO, a learned reward model, and optional GRPO. The Qwen experiment above used a separate set of EarlySciRev revision pairs. [Data and training workflow](docs/pipeline.md) · [Qwen experiment configuration](configs/experiments/qwen36-tcs/)

## Development

Run `make ci` for compilation, configuration validation, and the offline test suite. Model weights and training outputs are managed separately from the source code. The MIT license covers the code. [Development and reproducibility guide](docs/pipeline.md#development) · [License](LICENSE)
