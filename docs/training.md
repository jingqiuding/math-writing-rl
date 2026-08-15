# Training guide

This guide covers the implemented SFT, DPO, reward-model, and GRPO stages. The
recommended order is:

~~~text
adjudicated data -> SFT -> DPO
                         |
adjudicated data -> reward model
                         |
                         +----> optional GRPO from the DPO adapter
~~~

SFT and DPO are the practical baseline. Reward-model training and GRPO add
substantial compute and new failure modes; use them only after the baseline and data
have passed held-out human evaluation.

## Environment

Python 3.11 or newer is required. The optional training extra pins:

- Accelerate 1.14.0
- Datasets 5.0.1
- PEFT 0.20.0
- Transformers 5.15.0
- TRL 1.10.0
- bitsandbytes 0.50.1 on Linux

Install a CUDA-compatible PyTorch build separately, then:

~~~bash
python -m pip install -e '.[train,dev]'
math-writing-rl doctor
~~~

The supplied QLoRA configurations require CUDA and bitsandbytes. CPU runs are useful
only for configuration, unit tests, and a deliberately tiny local smoke model. The
GRPO smoke configuration does not itself provide such a model or download one.

## Data prerequisites

Run <code>build-datasets</code> first. The training code requires:

~~~text
DATASET_DIR/
  manifest.json
  sft/train.jsonl
  sft/validation.jsonl
  preference/train.jsonl
  preference/validation.jsonl
  reward/train.jsonl
  reward/validation.jsonl
  grpo/train.jsonl
  grpo/validation.jsonl
~~~

The train split must be non-empty. An empty validation split is allowed, which can
happen with small datasets and deterministic paper-level splitting. In that case the
training path changes the effective evaluation strategy to <code>no</code>, disables
evaluation, removes <code>eval_steps</code>, and rejects
<code>load_best_model_at_end=true</code>.

Before model loading, training recomputes the processed-manifest fingerprint and
verifies the selected train/validation shard paths, SHA-256 digests, and row counts.
Editing a processed shard or its manifest after dataset construction causes a
fail-closed error.

Required columns are:

| Stage | Directory | Required columns |
| --- | --- | --- |
| SFT | <code>sft</code> | <code>prompt</code>, <code>completion</code> |
| DPO | <code>preference</code> | <code>prompt</code>, <code>chosen</code>, <code>rejected</code> |
| Reward | <code>reward</code> | <code>prompt</code>, <code>chosen</code>, <code>rejected</code> |
| GRPO | <code>grpo</code> | <code>prompt</code>, <code>source_masked</code>, <code>expected_placeholders</code>, <code>review_required</code> |

Prompts and SFT/DPO/reward targets use conversational message arrays. GRPO retains
the unrendered metadata required by its local reward function.

## Configuration schemas

Configuration files are JSON. Unknown top-level fields are rejected.

### Model configuration

~~~json
{
  "schema_version": 1,
  "name": "qwen2.5-7b-instruct",
  "model_id": "Qwen/Qwen2.5-7B-Instruct",
  "revision": "IMMUTABLE_COMMIT",
  "family": "qwen2",
  "license": "Apache-2.0",
  "dtype": "bfloat16",
  "trust_remote_code": false,
  "attn_implementation": "sdpa",
  "eos_token": "<|im_end|>",
  "pad_token": "<|endoftext|>",
  "chat_template_kwargs": {},
  "supports_direct_generation": true
}
~~~

Supported dtypes are <code>float32</code>, <code>float16</code>, and
<code>bfloat16</code>. Remote model code is intentionally rejected. The tokenizer's
native chat template is used. Qwen 3's supplied preset passes
<code>{"enable_thinking": false}</code> during policy training and inference.

The <code>family</code> and <code>license</code> fields are recorded provenance; they
do not select code branches or enforce license policy. Verify the model card and pin
an immutable revision yourself.

For SFT, DPO, and reward training, the code attaches
<code>chat_template_kwargs</code> to every offline dataset example as expected by the
pinned TRL release. For GRPO it sets the corresponding configuration field. Inference
passes the same model-level mapping to <code>apply_chat_template</code>. Inspect
tokenized examples for any new model family whose template has optional reasoning
modes. Reserved call-control fields such as <code>tokenize</code>,
<code>return_tensors</code>, <code>add_generation_prompt</code>,
<code>chat_template</code>, and <code>tools</code> are rejected in the model-level
mapping.

<code>supports_direct_generation</code> is a fail-closed compatibility declaration.
When false, the configuration is accepted for SFT, DPO, and reward-model training but
rejected for GRPO and repository inference. The supplied DeepSeek-R1-Distill-Qwen
preset sets it to false because its official native generation prompt always begins
with <code>&lt;think&gt;</code> and has no supported non-thinking template argument. TRL's
offline prompt/completion preprocessing makes SFT, DPO, and reward training usable,
but generated reasoning would contaminate the editor candidate seen by the fidelity
and style reward. A custom DeepSeek integration must use the same verified template or
final-answer extraction behavior in both GRPO and inference before changing this flag.

### Training configuration

~~~json
{
  "schema_version": 1,
  "stage": "sft",
  "dataset_dir": "data/processed",
  "output_dir": "runs/sft",
  "seed": 42,
  "require_cuda": true,
  "initial_adapter_path": null,
  "resume_from_checkpoint": null,
  "quantization": {},
  "lora": {},
  "trainer": {},
  "reward": {}
}
~~~

Top-level fields have these meanings:

| Field | Meaning |
| --- | --- |
| <code>stage</code> | One of <code>sft</code>, <code>dpo</code>, <code>reward</code>, or <code>grpo</code> |
| <code>dataset_dir</code> | Processed dataset root containing <code>manifest.json</code> |
| <code>output_dir</code> | New run directory; non-empty output is refused unless resuming |
| <code>seed</code> | Transformers, trainer, and sampling seed |
| <code>require_cuda</code> | Fail before model loading if CUDA is unavailable |
| <code>initial_adapter_path</code> | Existing causal-LM PEFT adapter to continue training |
| <code>resume_from_checkpoint</code> | Passed to TRL Trainer as null, Boolean, or checkpoint path |
| <code>quantization</code> | Optional 4-bit or 8-bit bitsandbytes loading |
| <code>lora</code> | New PEFT adapter settings when no initial adapter is loaded |
| <code>trainer</code> | Passed to the stage-specific TRL configuration |
| <code>reward</code> | GRPO scorer and hard-gate settings |

Nested trainer fields are checked when the corresponding TRL config is constructed.
Run <code>validate-config</code> first, but remember that it does not instantiate TRL,
load data, contact Hugging Face, or estimate memory.

~~~bash
math-writing-rl validate-config \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/sft-qlora.json
~~~

## Quantization and LoRA

When quantization is enabled:

- <code>bits</code> must be 4 or 8;
- 4-bit mode supports NF4, configurable compute dtype, and double quantization;
- 8-bit mode uses standard bitsandbytes 8-bit loading; and
- the existing-adapter path prepares the base model for k-bit training.

When creating a new adapter, the supplied presets use
<code>target_modules="all-linear"</code>. SFT uses a causal-LM LoRA adapter. The
reward stage uses sequence-classification LoRA and saves the scalar
<code>score</code> head.

If <code>initial_adapter_path</code> is set, the code loads that adapter as trainable
and does not add a second adapter. It rejects an initial causal-LM adapter for the
reward stage.

Configuration validation rejects quantized training without either a new LoRA adapter
or <code>initial_adapter_path</code>. It also rejects enabling a new LoRA adapter
while supplying an initial adapter. The supplied DPO and GRPO configs disable creation
of a new adapter because they continue an existing SFT or DPO adapter.

## Stage 1: SFT

SFT learns the editing instruction and output contract. Targets contain only the
assistant response, and the supplied configuration enables completion-only loss.
Packing is disabled to keep paragraph examples separate.

~~~bash
math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/sft-qlora.json
~~~

The default preset uses:

- 4-bit NF4 QLoRA;
- rank 32, alpha 64 LoRA;
- two epochs;
- learning rate 2e-4;
- maximum length 2048; and
- adapter output under <code>runs/sft/adapter</code>.

These are starting values, not universally appropriate hyperparameters. Inspect
truncation, copy-target frequency, token lengths, validation loss, and held-out
fidelity.

## Stage 2: DPO

DPO learns from the blinded preference direction after mathematical equivalence has
been accepted. The supplied config loads
<code>runs/sft/adapter</code> as a trainable adapter:

~~~bash
math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/dpo-qlora.json
~~~

With the pinned TRL 1.10 and PEFT 0.20 stack, DPO receives the continued
<code>PeftModel</code> and <code>ref_model=None</code>. TRL copies the initial
<code>default</code> adapter into a frozen <code>ref</code> adapter and uses it for
reference forwards, while the default adapter remains the trainable policy. This
avoids loading a second base model. Confirm adapter names, trainable parameters, loss,
and memory in a small run before scaling.

The default preset uses beta 0.1, sigmoid loss, one epoch, and learning rate 1e-5.
Evaluate against SFT rather than assuming DPO improved either style or fidelity.

## Stage 3: reward model

The reward stage is independent of the causal-LM editing adapter. It loads the base
model as a one-label sequence classifier and trains on pairwise chosen/rejected
examples:

~~~bash
math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/reward-qlora.json
~~~

The default learning rate is 1e-3 because only a small LoRA adapter and score head are
trained. Check for instability and tune on paper-grouped validation data. Preserve
the generated tokenizer and adapter directory together.

See [reward.md](reward.md) for calibration and evaluation requirements.

## Stage 4: optional GRPO

GRPO samples multiple candidate edits per prompt and uses the hard-gated reward:

~~~bash
math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/grpo-qlora.json
~~~

The default preset continues <code>runs/dpo/adapter</code> and loads the style reward
adapter from <code>runs/reward/adapter</code>. Check both paths and model identities.
Because the preset has nonzero beta and continues a PEFT policy, the pinned TRL
version snapshots the initial <code>default</code> adapter into a frozen
<code>ref</code> adapter before optimization.

The supplied GRPO configuration is a **two-GPU, one-policy-process layout**:

- the policy process uses the default CUDA device, normally <code>cuda:0</code>;
- the quantized style reward model is explicitly placed on <code>cuda:1</code>; and
- <code>world_size_hint</code> remains 1 because there is one policy process.

Run it with GPUs 0 and 1 visible:

~~~bash
CUDA_VISIBLE_DEVICES=0,1 math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/grpo-qlora.json
~~~

Do not launch this unchanged configuration with the two-process Accelerate profile:
each policy process would construct a scorer targeting the same fixed reward device.
For distributed-policy GRPO, copy the configuration, update
<code>world_size_hint</code>, and design rank-specific reward placement before
launching.

The configuration validator requires:

~~~text
(per_device_train_batch_size * world_size_hint
 * gradient_accumulation_steps) % num_generations == 0
~~~

Set <code>world_size_hint</code> to the actual number of training processes. It is a
validation hint and is removed before constructing the TRL config.

The style reward model is separately loaded on the configured device. The supplied
preset uses 4-bit NF4 loading on <code>cuda:1</code>, but it remains a separate model.
Plan policy, reference, generation, optimizer, and reward-model memory together.

The <code>grpo-smoke-test.json</code> configuration permits the simple heuristic
reward for a one-step smoke test. It is not suitable for model-quality training.

## Distributed launch

The repository includes a one-process profile for GPU 0 and a two-process,
single-node profile for all visible GPUs. Launch a single-GPU run with:

~~~bash
accelerate launch \
  --config_file configs/accelerate/single-gpu.yaml \
  --module mathwriting_rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/sft-qlora.json
~~~

Launch on two local GPUs with:

~~~bash
accelerate launch \
  --config_file configs/accelerate/multi-gpu.yaml \
  --module mathwriting_rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/sft-qlora.json
~~~

The multi-GPU file has <code>num_processes: 2</code>. Copy and edit it when using a
different number or subset of GPUs; keep <code>gpu_ids</code> and
<code>num_processes</code> consistent. Both profiles request bfloat16, which requires
compatible hardware and must agree with the training configuration.

Keep one shared output directory. The run-manifest setup, dataset mapping, tokenizer
and metric writes, completion marker, and synchronization are coordinated through
Accelerate's process state; TRL handles rank-aware model saving. For GRPO, make
<code>world_size_hint</code> match the Accelerate process count. Also plan
the learned style model's explicit device carefully: every policy process constructs
the scorer, so an unexamined fixed <code>cuda:0</code> or <code>cuda:1</code> setting
can create contention. Test a short run before committing a multi-GPU allocation.

The profiles follow Accelerate's custom configuration format. The
[official launch guide](https://huggingface.co/docs/accelerate/en/basic_tutorials/launch)
documents <code>--config_file</code>, process counts, and multi-node fields.

This repository does not ship a DeepSpeed or FSDP configuration. Add one only after
verifying compatibility with PEFT, bitsandbytes, the selected model architecture, and
the pinned training stack.

## Checkpoints and resume

Trainer checkpoints are placed under:

~~~text
OUTPUT_DIR/checkpoints/checkpoint-N/
~~~

The run directory also contains <code>run_manifest.json</code>. On reuse of a
non-empty output directory, the code requires:

- a truthy <code>resume_from_checkpoint</code>;
- an existing run manifest;
- the same model/training configuration fingerprint; and
- the same processed-dataset fingerprint.

The resume value is passed directly to <code>trainer.train</code>. A Boolean true asks
the Trainer to find a checkpoint; a string names a checkpoint path. Checkpoint
selection is normalized to null when computing the immutable run fingerprint, so an
interrupted run created with null can later be resumed with true or a path without
changing its semantic configuration identity.

Do not delete or hand-edit the run manifest. Do not change the dataset, model
revision, LoRA topology, quantization, batch settings, or other immutable training
fields while resuming. Copy a configuration for a new experiment instead of reusing
an output directory.

On success the trainer saves:

~~~text
OUTPUT_DIR/
  run_manifest.json
  checkpoints/
  adapter/
    adapter files
    tokenizer files
  train_metrics.json
  _SUCCESS
~~~

An interrupted run remains marked <code>status=training</code> and has no
<code>_SUCCESS</code>.

## Run manifest

The manifest records:

- schema version and status;
- model configuration;
- training configuration;
- SHA-256 configuration fingerprint;
- processed-dataset fingerprint;
- Python and platform versions; and
- installed versions of Torch, Transformers, TRL, PEFT, Datasets, and Accelerate.

It does not currently record a Git commit, GPU model, CUDA driver/runtime, tokenizer
hash, base-model file hashes, Poppler version, or upstream annotation commands.
Record those externally for archival experiments.

## Inference after training

Input:

~~~json
{"id":"draft-1","draft":"We prove that $f(x)>0$ for all $x$.","review_required":false}
~~~

Command:

~~~bash
math-writing-rl infer \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --adapter runs/dpo/adapter \
  --input data/inference/drafts.jsonl \
  --out runs/inference/predictions.jsonl \
  --reward-config configs/local/learned-reward.json \
  --candidates 4 \
  --load-in-4bit
~~~

The model's native tokenizer chat template is used. The editor sees a masked draft
and a read-only placeholder mapping. The original is included as a candidate.
Unsafe placeholder restoration and low-scoring edits fall back to the original.

<code>review_required=true</code> is a strong inference/reward contract: the reward
prefers the exact string <code>NEEDS_REVIEW</code> and treats an edit as invalid.
Inference adds that exact abstention as a deterministic candidate, so the contract
does not depend on a sampled completion producing it. A source that cannot be safely
masked also emits an evaluable safety-abstention row rather than disappearing from
metrics or being mislabeled as an original-text fallback.
The current processed-dataset builder rejects binary preference rows marked
review-required, so it does not create supervised abstention examples automatically.

## Deterministic evaluation

~~~bash
math-writing-rl evaluate \
  --predictions runs/inference/predictions.jsonl \
  --out runs/inference/metrics.json
~~~

The deterministic report is useful for regression testing, but it cannot decide
whether a fluent edit preserves meaning. Keep a separate, blinded human evaluation
set and compare:

- unchanged baseline;
- base model;
- SFT;
- SFT+DPO; and
- GRPO, if trained.

## Promotion checklist

- Base model and dataset licenses approved for the intended use.
- Immutable model revision recorded.
- No paper leakage across splits; cross-paper duplicates audited.
- SFT, DPO, and reward data derived only from adjudicated equivalent pairs.
- Deterministic fidelity violations investigated by slice.
- Blinded human mathematical-equivalence pass rate meets the frozen threshold.
- Blinded human writing preference beats both unchanged and prior-stage baselines.
- Copy, abstention, and fallback rates are acceptable.
- Reward model evaluated on unseen papers and venues.
- Adversarial quantifier, number, negation, reference, and LaTeX tests pass.
- Inference fallback behavior tested on malformed and unsupported input.
- Full environment and configuration archived.
