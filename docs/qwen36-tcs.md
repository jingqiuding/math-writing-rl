# What did Qwen learn from mathematical revisions?

We fine-tuned the text decoder of Qwen3.6-27B to edit theoretical computer
science passages. On held-out references, the tuned model predicted the authors'
revision tokens more accurately. When asked to generate its own edits, it
became more conservative. Reader judgments of clarity are still pending.

## Results on one H100

| Measure | Base Qwen | Qwen after SFT |
| --- | ---: | ---: |
| Validation cross-entropy (nats per revision token) | 1.183 | 0.813 |
| Validation next-token accuracy | 78.61% | 81.53% |
| Raw generations with changes beyond whitespace and restorable placeholders | 34 | 10 |
| Exact copies of the draft | 0 | 16 |
| Whitespace-only changes | 0 | 9 |
| Generations with invalid placeholders | 1 | 0 |
| Generations flagged by a deterministic fidelity check | 14 | 0 |
| Original drafts delivered by the edit selector | 32 | 35 |

The first two rows use 230 validation pairs. The remaining rows use one greedy
generation from each model on the same 35 test papers. The four generation
categories sum to 35 per model. A fidelity flag can overlap any category.
Checks cover changes to protected LaTeX, numbers and logic-sensitive wording.
A clean check still requires a mathematical judgment.

The distinction between the last two rows matters for an editing tool. All ten
tuned proposals with changes beyond whitespace passed the checks. The selector
still returned the original draft on every paper. A reader reviewing the raw
proposals can tell us whether the selector passed over useful edits.
[Aggregate results](../examples/results/qwen36-tcs.json)

![Training loss by optimizer update and validation loss before and after fine-tuning](qwen36-tcs-loss.png)

The blue series shows training loss and its ten-update moving average. The two
red diamonds are the only validation measurements. They record a 31.3% drop in
loss from update 0 to 245.

## Training and data

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen3.6-27B`, revision `1cda14dd71a3f47115850eb790f416f165da1cb5` |
| Input | Text decoder and native chat template, thinking disabled |
| Training | 1,954 revision pairs from 1,125 papers, one epoch, 245 updates |
| Validation | 230 pairs from 141 papers |
| Test pool | 215 pairs from 147 papers, 35 distinct papers selected for generation |
| QLoRA | 4-bit NF4 base, double quantization, BF16 compute, rank 16, alpha 32, dropout 0.05, all linear projections of the text decoder |
| Optimization | Learning rate 0.0001, microbatch 1, gradient accumulation 8, seed 42 |
| Length limits | 2,560 tokens per training sequence, up to 768 new tokens per edit |
| Hardware and runtime | One H100 80 GB, 31.3 minutes of trainer-reported runtime for full SFT |

The source is EarlySciRev, which used an LLM to identify likely revisions in
author-supplied LaTeX. Each paper belongs to one split. The cohort audit checks
the paper split, hashes, token lengths and the boundary between prompt and
completion. Validation loss measures prediction of a reference edit with its
preceding tokens provided. The generation evaluation supplies only the source
passage. The project code is MIT-licensed. The upstream dataset lists CC BY-NC-SA
4.0, and the model lists Apache-2.0. The public results contain aggregate counts.
[Dataset card](https://huggingface.co/datasets/taln-ls2n/EarlySciRev) ·
[Model card](https://huggingface.co/Qwen/Qwen3.6-27B) ·
[Experiment configuration](../configs/experiments/qwen36-tcs/sft.json)

## Reproduce the run

From the repository root, reconstruct the data from the pinned upstream files.
The command downloads about 2.33 GB of source data. Allow additional space for
processed files. To reuse the original downloads, pass `--raw-dir` and their
directory in place of `--download`.

```bash
python -m pip install pyarrow
PYTHONPATH=src python scripts/rebuild_qwen36_inputs.py --download --out runs/qwen36-rebuilt
```

Install a CUDA-enabled PyTorch build for your GPU and the pinned training
dependencies. The measured run used PyTorch 2.8.0 with CUDA 12.8 and
`flash-linear-attention==0.6.1` for the DeltaNet kernels. Reserve space for the
52 GiB Hub checkpoint in addition to dependencies and training outputs.

```bash
python -m pip install -e '.[train]'
python -m pip install 'flash-linear-attention==0.6.1'
PYTHONPATH=src python scripts/run_qwen36_tcs.py prepare \
  --dataset-dir runs/qwen36-rebuilt/dataset --cohort runs/qwen36-rebuilt/cohort.jsonl
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/run_qwen36_tcs.py gpu
```

The GPU launcher first performs a one-update smoke test on the longest training
example (2,377 tokens in this cohort). It then runs the base model, trains a
fresh adapter, generates tuned edits, and builds the blinded review packet.
To run on a different machine, use `bundle` after `prepare`, transfer the
generated archive privately, and run `gpu` from its extracted `qwen36-tcs`
directory with the same dependencies. To resume after a completed stage, use
`smoke`, `baseline`, `train`, `evaluate` or `compare` individually.

To reproduce the summary and plot, install Matplotlib in your analysis
environment and run the summarizer on the completed output directory.

```bash
python -m pip install matplotlib
python scripts/summarize_qwen36_run.py runs/qwen36-tcs-v1
```

The script checks the prediction hashes and matched drafts, then writes
`summary.json` and `loss-curve.png`. Trained adapter files and raw generations
are written under `runs/qwen36-tcs-v1/`.

## Evaluate writing quality

Give a TCS reader `blind/review.jsonl` and keep the answer key with the study
owner. The reader sees the original plus two raw generations in randomized A/B
order. For each generation, fill in `A_preserves_math` or `B_preserves_math`
with `true`, `false`, `"uncertain"`, `"incomplete"` or `"abstained"`. When both
preserve the mathematics, set `writing_preference` to `"A"`, `"B"`, `"tie"` or
`"uncertain"`. Otherwise leave it `null`. Save the completed packet as
`rated.jsonl` and score it.

```bash
PYTHONPATH=src python scripts/qwen36_evaluation.py score \
  --review rated.jsonl --key runs/qwen36-tcs-v1/blind/private-key.jsonl \
  --out runs/qwen36-tcs-v1/human-metrics.json
```

For an optional cross-model comparison, `scripts/run_qwen36_tcs.py olmo --adapter PATH`
uses the existing OLMo editor on the same drafts. The launcher verifies the
adapter checksum. Run `compare-olmo --against base` or `compare-olmo --against tuned`
to prepare a separate review packet. The table above compares only base and
tuned Qwen.
