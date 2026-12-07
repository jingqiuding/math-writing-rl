# Math Writing RL

Math Writing RL is a constrained post-training pipeline for building a conservative
mathematical-writing editor from OpenReview revision data. It supports supervised
fine-tuning (SFT), direct preference optimization (DPO), pairwise reward-model
training, and optional group relative policy optimization (GRPO) on Hugging Face
open-weight causal language models.

The repository is designed around one rule: **a writing improvement must never be
allowed to compensate for changed mathematics**. LaTeX spans, citations, references,
labels, numbers, and logic-sensitive words are protected or checked before a style
score is used. At inference time, the unchanged draft is always a candidate and is
selected when no generated edit clears the configured margin.

This is a research pipeline, not an automatic source of gold labels. A later
OpenReview manuscript is not necessarily better written and may contain new results,
corrected mathematics, or changed assumptions. PDF alignment and reviewer-keyword
signals only create annotation candidates. The OpenReview pipeline requires human
mathematical-fidelity review and blinded writing-preference annotation. The
EarlySciRev experiment below uses a separate source of supervised revision pairs.

## Try Margin, the local writing editor

Paste a mathematical passage of up to 4,000 characters into Margin to review the
editor's proposed wording. Accept, dismiss or undo individual edits, then copy the
reviewed passage. The editor defaults to local inference. You can also send a
passage to a cloud model. In both modes, Margin checks formulas, citations and
selected changes of claim before showing an edit. Readers make the final
decision about mathematical meaning.

Local inference requires Python 3.11+, a local `llama-server` (tested with
llama.cpp build b12776), and two GGUF files. The tested base is the Q8_0 conversion
of **allenai/OLMo-2-1124-7B-Instruct** at revision
`470b1fba1ae01581f270116362ee4aa1b97f4c84`. The tested editor uses
`tcs-sft-broad-v1.f32.gguf`, a LoRA adapter trained on 1,954 theoretical CS
revision pairs. Obtain the trained adapter separately from the project maintainer,
or supply your own compatible OLMo editing adapter converted to GGUF.
[Base checkpoint](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/tree/470b1fba1ae01581f270116362ee4aa1b97f4c84) ·
[llama.cpp runtime](https://github.com/ggml-org/llama.cpp)

From the repository root, set the paths for your installation and start the app.

```bash
export POLISH_LLAMA_SERVER=/path/to/llama-server
export POLISH_BASE_GGUF=/path/to/OLMo-2-1124-7B-Instruct.Q8_0.gguf
export POLISH_ADAPTER_GGUF=/path/to/tcs-sft-broad-v1.f32.gguf
PYTHONPATH=src python3 -m mathwriting_rl.polish_app
```

Open [Margin](http://127.0.0.1:8765/), choose **Try an example**, then
**Suggest edits**. The first request loads the model. Use `--port` to change the
local port or press Ctrl+C in the terminal to stop it. After package installation,
`math-writing-polish` starts the same app.

### Polish with a cloud model

For cloud-only use, start Margin with
`PYTHONPATH=src python3 -m mathwriting_rl.polish_app`. You can skip the GGUF
downloads and local model setup. On **Polish**, choose **Cloud model**.

- **Provider API or RunPod.** Type the model ID supplied by your provider,
  enter its base URL and API key, and click **Use API model**. For a self-hosted
  fine-tune, use the ID under which your inference server serves the editor
  and its adapter. [Open the model ID field](http://127.0.0.1:8765/?model=cloud#cloud-model-id)
- **ChatGPT plan.** Install the sign-in dependency with
  `python -m pip install -e '.[review]'` and connect an eligible ChatGPT
  account. On **Polish**, choose one of the model IDs available to that account
  and click **Use ChatGPT model**.

Check the displayed provider and model, then click **Suggest edits**.
This sends the passage to that model. The browser shows
individual changes for you to accept or dismiss. Polish and Review share the
provider connection, and choosing **Local editor** uses the local LoRA.

### Review an argument

Open **Review** in Margin and choose **Try a worked example**. The example
examines a greedy matching argument on four vertices. Each note quotes the
passage, explains one issue and gives the author a concrete check or a shorter
proof. **Locate in excerpt** selects the corresponding text. The worked example
runs offline and includes a source for the matching theorem.

Open the [review page](http://127.0.0.1:8765/review) and choose a model connection.

- **ChatGPT plan.** Install the sign-in dependencies with
  `python -m pip install -e '.[review]'`. Select **Continue with ChatGPT**,
  choose your account on OpenAI’s sign-in page, and allow Margin to use your
  plan. Return to Margin to see the models available to that account. Plan
  mode uses the public Responses API with your granted ChatGPT allowance or
  available ChatGPT credits. Access depends on your plan and workspace.
  [OpenAI’s guide for locally hosted apps](https://developers.openai.com/siwc/token-sharing-open-source)
- **API key.** Enter the **Model ID** and base URL supplied by a compatible
  Chat Completions provider. A hosted endpoint requires HTTPS and a key. For
  a local model, use its loopback URL (for example, `http://127.0.0.1:8000/v1`)
  and its served model ID. The endpoint must support JSON object responses.

Paste a passage and its assumptions. You can also add the bibliography and
literature search terms.
**Run review** sends the excerpt and supplied references to the displayed model.
Only the search terms go to Crossref. A blank search skips literature lookup.

Active ChatGPT credentials and API keys stay in the local server's memory.
Margin retains its installation ID and account registration identifiers for
returning sign-ins. After a server restart, use **Continue with ChatGPT**
again. **Disconnect** signs the account out of Margin. You can also manage
plan usage and permissions in [ChatGPT settings](https://chatgpt.com/settings/usage).
To supply API-key defaults at startup, set `MARGIN_REVIEW_MODEL`,
`MARGIN_REVIEW_BASE_URL` and, for a hosted provider, `MARGIN_REVIEW_API_KEY`.

The reviewer can flag a proposed counterexample, a step requiring an additional
assumption, a possible citation or a simpler argument. Each returned note must
match a unique quotation from the passage. Literature suggestions draw from up
to five DOI-linked records. The author can follow the link to check the theorem,
its hypotheses and whether the manuscript already cites it. This is a separate
review pass from the Qwen editing experiment below. Its accuracy and usefulness
on real papers still need reader evaluation.

## Qwen3.6-27B mathematical editing experiment

We trained a rank-16 QLoRA adapter on 1,954 theoretical computer science revision
pairs on one H100. After one epoch, validation loss on 230 reference revisions fell
from **1.183 to 0.813**. On 35 held-out papers, automated fidelity checks flagged
**14 base-model generations and 0 tuned generations**. The tuned editor copied
16 drafts exactly, changed only whitespace in 9 and edited the wording or symbols
in 10. Reader preference remains unmeasured.

[Experiment and reproduction guide](docs/qwen36-tcs.md) ·
[Loss curve](docs/qwen36-tcs-loss.png) ·
[Machine-readable results](examples/results/qwen36-tcs.json)

## What is implemented

- Validation of schema-v1 output from the companion OpenReview collector.
- Defense-in-depth checks for public accessibility, exact license allowlists,
  replay/artifact/version agreement, blob location, distinct revisions, and SHA-256
  integrity.
- PDF text extraction with Poppler <code>pdftotext -layout</code>.
- Monotone paragraph alignment and weak change fingerprints.
- Deterministic chronology-blinded A/B annotation tasks and private unblinding keys.
- Consensus adjudication with an optional explicit adjudicator override.
- Paper-grouped SFT, DPO, reward-model, and GRPO JSONL datasets.
- LaTeX masking and exact restoration for supported math, citation, reference, and
  label constructs.
- Hard fidelity tripwires for placeholders, ordered number/logic/math-symbol/raw-TeX
  sequences, new LaTeX, control characters, and extreme length changes.
- LoRA or QLoRA training through Transformers, PEFT, Datasets, Accelerate, and TRL.
- Direct-generation presets for Qwen and GLM, plus a fail-closed
  SFT/DPO/reward-only DeepSeek-R1-Distill-Qwen preset.
- Learned style-reward loading for GRPO and inference.
- Multi-candidate inference with abstention and original-text fallback.
- Offline unit tests that do not download models, datasets, or dependencies.

## What is not implemented

- Automatic semantic-equivalence certification.
- Automatic gold-label creation from chronology, acceptance, reviewer scores, or
  writing-keyword matches.
- Reliable reconstruction of LaTeX mathematics from PDFs.
- Near-duplicate or author-level leakage detection across different papers.
- Annotation UI hosting or annotator identity management.
- A legal determination that a particular paper or model license permits training.
- Production model serving.

## Pipeline

~~~text
OpenReview collector run
        |
        | exact rights, provenance, and blob checks
        v
resolved revision pairs
        |
        | PDF extraction and monotone paragraph alignment
        v
unalabeled passage candidates
        |
        | chronology-blinded mathematical and writing review
        v
adjudicated equivalent preference pairs
        |
        +----------> SFT
        +----------> DPO
        +----------> scalar style reward model
        +----------> GRPO prompts
                         |
                         | hard fidelity gate, then style utility
                         v
                  optional GRPO policy
~~~

For most projects, start with SFT followed by DPO. Add a reward model only after
collecting a sufficiently large held-out preference set. Treat GRPO as an optional
experimental stage after the SFT/DPO editor and the reward model have independently
passed human evaluation.

## Requirements

- Python 3.11 or newer.
- Poppler's <code>pdftotext</code> executable for PDF alignment.
- A separately installed PyTorch build compatible with the target CUDA runtime for
  training or model inference.
- Linux and a supported CUDA GPU for the supplied bitsandbytes QLoRA configurations.

The core data and annotation pipeline uses only the Python standard library.
Training dependencies are pinned in the <code>train</code> optional extra. PyTorch is
intentionally not pinned because the correct wheel depends on the CUDA environment.

## Installation

For the data pipeline and offline tests:

~~~bash
cd /home/jingqiu-ding/math-writing-rl
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
math-writing-rl doctor
make test
~~~

For training, install the appropriate PyTorch build first, then install the pinned
training stack:

~~~bash
python -m pip install -e '.[train,dev]'
math-writing-rl doctor
~~~

The doctor command reports Python, Poppler, the training packages, and CUDA
availability. It does not download or validate a model:

~~~json
{
  "core_data_pipeline_ready": true,
  "training_stack_ready": true,
  "cuda_available": true
}
~~~

## Prepare an OpenReview collector run

The input must come from the companion <code>openreview-writing-data</code> collector
with licensed manuscript files downloaded. For example:

~~~bash
openreview-writing-data collect ICLR.cc/2025/Conference \
  --out collector-runs/iclr-2025 \
  --download-files \
  --allowed-license "CC BY 4.0"
~~~

Public visibility is not the same as permission to train. Choose the collector and
training allowlists for the intended use after appropriate license review. Missing
licenses are rejected by this repository even if the collector was explicitly told
to download them.

## End-to-end data workflow

### 1. Ingest and verify revision pairs

~~~bash
math-writing-rl ingest-openreview \
  --collector-run collector-runs/iclr-2025 \
  --out data/resolved \
  --allowed-license "CC BY 4.0"
~~~

Repeat <code>--allowed-license</code> for every exact license value approved for the
project. By default, ingestion requires:

- schema-v1 collector and paper records;
- an anonymous/public-only run, or explicitly public version and feedback readers
  when an authenticated collector produced the record;
- no replay-mismatch or destructively-modified-edit flag;
- an intervening writing-feedback signal;
- changed PDF artifacts on both sides;
- matching, allowlisted artifact and version licenses;
- blobs contained under the collector's <code>blobs</code> directory; and
- matching SHA-256 digests.

The output contains:

~~~text
data/resolved/
  resolved_pairs.jsonl
  rejected_pairs.jsonl
  ingest_summary.json
~~~

<code>--allow-authenticated-source</code> and
<code>--allow-without-writing-signal</code> relax retrieval checks only. They do not
create permission, public status, mathematical equivalence, or reward labels.

### 2. Extract and align changed passages

~~~bash
math-writing-rl align-openreview \
  --resolved data/resolved/resolved_pairs.jsonl \
  --out data/alignment/aligned.jsonl \
  --minimum-similarity 0.45
~~~

The command rechecks each blob's location, SHA-256, field, and PDF signature, invokes
<code>pdftotext -layout -enc UTF-8</code>, splits text into paragraph-like blocks,
and performs a monotone global alignment. Exact and near-identical pairs are omitted.
Every emitted row is flagged
<code>pdf_math_parse_ambiguous</code> and
<code>human_fidelity_review_required</code>. Changed number and mathematical-character
fingerprints add further flags.

Sibling files <code>alignment_failures.jsonl</code> and
<code>alignment_summary.json</code> record failures and counts.

PDF extraction is lossy. It can reorder text, drop symbols, confuse columns, flatten
equations, and turn typeset mathematics into Unicode or plain text. The fingerprints
are triage signals only, not proof that mathematical content was preserved.

Ingestion exposes <code>--artifact-field</code>, but the implemented alignment stage
accepts only resolved artifacts marked as <code>pdf</code> and verifies a PDF file
signature. Other attachment types require a separate extractor.

### 3. Export blinded annotation tasks

~~~bash
math-writing-rl export-annotations \
  --aligned data/alignment/aligned.jsonl \
  --tasks data/annotation/tasks.jsonl \
  --private-key data/annotation/private-key.jsonl \
  --seed annotation-round-1
~~~

The blinded task file contains passages A and B without chronology. The private key
contains the A/B-to-before/after mapping, the complete source alignment row, file
paths, and provenance. Keep it unavailable to annotators and out of public dataset
releases.

See [docs/annotation.md](docs/annotation.md) for the label schema and review protocol.

An entirely synthetic fixture is included for an offline annotation/build smoke test:

~~~bash
mkdir -p /tmp/math-writing-rl-demo

math-writing-rl export-annotations \
  --aligned examples/annotation/aligned.synthetic.jsonl \
  --tasks /tmp/math-writing-rl-demo/tasks.jsonl \
  --private-key /tmp/math-writing-rl-demo/private-key.jsonl \
  --seed synthetic-demo

math-writing-rl adjudicate \
  --labels examples/annotation/labels.synthetic.jsonl \
  --private-key /tmp/math-writing-rl-demo/private-key.jsonl \
  --out /tmp/math-writing-rl-demo/adjudicated.jsonl

math-writing-rl build-datasets \
  --annotations /tmp/math-writing-rl-demo/adjudicated.jsonl \
  --out /tmp/math-writing-rl-demo/processed \
  --train-fraction 1.0 \
  --validation-fraction 0.0 \
  --test-fraction 0.0
~~~

The fixture is fabricated for software validation and must not be treated as research
data.

### 4. Collect votes and adjudicate

Each line of the label file must contain at least:

~~~json
{
  "task_id": "TASK_ID",
  "annotator_id": "internal-reviewer-id",
  "fidelity": "equivalent",
  "preference": "A"
}
~~~

Then adjudicate:

~~~bash
math-writing-rl adjudicate \
  --labels data/annotation/labels.jsonl \
  --private-key data/annotation/private-key.jsonl \
  --out data/annotation/adjudicated.jsonl \
  --minimum-agreement 2
~~~

Only a unique fidelity/preference/review-required vote triple meeting the agreement
threshold, or one explicitly marked <code>"adjudicator": true</code>, is accepted.
Duplicate votes from one annotator and multiple adjudicator rows for one task are
rejected.
Unresolved items are written to
<code>data/annotation/unresolved_annotations.jsonl</code>.

### 5. Build grouped datasets

~~~bash
math-writing-rl build-datasets \
  --annotations data/annotation/adjudicated.jsonl \
  --out data/processed \
  --split-seed math-writing-v1 \
  --train-fraction 0.90 \
  --validation-fraction 0.05 \
  --test-fraction 0.05
~~~

Only rows with <code>fidelity=equivalent</code>, a binary canonical preference of
<code>before</code> or <code>after</code>, resolved annotation-policy evidence,
<code>review_required=false</code>, and a passing deterministic fidelity gate are
admitted. Other rows go to <code>data/processed/rejected.jsonl</code>. All passages
from one paper are assigned to the same split by a deterministic hash of the paper
ID.

The generated layout is:

~~~text
data/processed/
  manifest.json
  rejected.jsonl
  sft/{train,validation,test}.jsonl
  preference/{train,validation,test}.jsonl
  reward/{train,validation,test}.jsonl
  grpo/{train,validation,test}.jsonl
~~~

The manifest includes SHA-256 and row counts for every generated shard and the
rejected-row file.

When the human preference is the original passage, SFT receives a conservative copy
target by default. Pass <code>--exclude-copy-sft</code> to remove those identity
targets from SFT only; they remain useful negative/positive comparisons for DPO and
reward-model training.

## Model configurations

The supplied model presets are ordinary, strict schema-v1 JSON files:

| Preset | Hugging Face model ID | Family |
| --- | --- | --- |
| <code>qwen2.5-7b-instruct.json</code> | <code>Qwen/Qwen2.5-7B-Instruct</code> | Qwen 2 |
| <code>qwen3-4b.json</code> | <code>Qwen/Qwen3-4B</code> | Qwen 3; policy training and inference request non-thinking rendering |
| <code>deepseek-r1-distill-qwen-7b.json</code> | <code>deepseek-ai/DeepSeek-R1-Distill-Qwen-7B</code> | Qwen 2 architecture; SFT/DPO/reward only |
| <code>glm4-9b-0414.json</code> | <code>zai-org/GLM-4-9B-0414</code> | GLM 4 |

The repository always sets <code>trust_remote_code=false</code>; configurations that
request remote code are rejected. The preset <code>license</code> field is provenance
metadata, not an enforced legal gate. Verify each current model card and intended use.
For reproducible work, replace the mutable <code>"revision": "main"</code> value with
an immutable repository commit.

The DeepSeek-R1-Distill tokenizer's native generation prompt unconditionally starts
an assistant turn with <code>&lt;think&gt;</code> and exposes no supported non-thinking
switch. That reasoning text is not a valid editor response. Its preset therefore sets
<code>supports_direct_generation=false</code>: configuration validation rejects GRPO,
and inference rejects the preset before loading a model. Offline SFT, DPO, and scalar
reward-model training remain available because TRL renders completed assistant turns
and handles the prompt/common-prefix discrepancy. Enabling DeepSeek policy generation
requires a separately tested template or final-answer extraction path used identically
in GRPO and inference; this repository does not pretend that simply dropping reasoning
text is semantics-preserving.

Validate a supported model/training pair without downloading a model:

~~~bash
math-writing-rl validate-config \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/sft-qlora.json
~~~

## Training

The supplied sequence is:

~~~bash
math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/sft-qlora.json

math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/dpo-qlora.json

math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/reward-qlora.json

math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/grpo-qlora.json
~~~

Before running, inspect and update every <code>dataset_dir</code>,
<code>output_dir</code>, <code>initial_adapter_path</code>, base-model revision, batch
size, and device setting. The DPO preset continues
<code>runs/sft/adapter</code>; the GRPO preset continues
<code>runs/dpo/adapter</code> and scores with
<code>runs/reward/adapter</code>.

Training recomputes the processed-manifest fingerprint and verifies the selected
train/validation shard paths, SHA-256 digests, and row counts before loading a model.
It refuses tampered data and refuses to overwrite a non-empty output directory.
Successful runs contain:

~~~text
runs/STAGE/
  run_manifest.json
  checkpoints/
  adapter/
  train_metrics.json
  _SUCCESS
~~~

The run manifest records resolved model and training configurations, their
fingerprint, the processed-dataset fingerprint, and important package versions.

See [docs/training.md](docs/training.md) for stage semantics, QLoRA constraints,
distributed launch, checkpoint behavior, and promotion checks. See
[docs/reward.md](docs/reward.md) before enabling GRPO.

## Inference

Inference input is JSONL with a string <code>draft</code> and optional
<code>review_required</code>:

~~~json
{"id":"example-1","draft":"For $x>0$, this argument clearly shows the result.","review_required":false}
~~~

Generate four candidates, score them, and retain the original when no safe candidate
beats the configured margin:

~~~bash
math-writing-rl infer \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --adapter runs/dpo/adapter \
  --input data/inference/drafts.jsonl \
  --out runs/inference/predictions.jsonl \
  --reward-config configs/local/learned-reward.json \
  --candidates 4 \
  --maximum-new-tokens 512 \
  --temperature 0.7 \
  --minimum-style-margin 0.02 \
  --load-in-4bit
~~~

For a format example, use
<code>examples/inference/drafts.synthetic.jsonl</code> as the input. Running inference
still requires the configured base model and adapter to be locally available or
downloadable.

If <code>--reward-config</code> is omitted, inference uses the bounded heuristic
scorer intended for smoke tests. A learned reward file has this shape:

~~~json
{
  "style_model": {
    "model_id": "Qwen/Qwen2.5-7B-Instruct",
    "revision": "IMMUTABLE_COMMIT",
    "adapter_path": "runs/reward/adapter",
    "device": "cuda:0",
    "dtype": "bfloat16",
    "load_in_4bit": true,
    "quant_type": "nf4",
    "compute_dtype": "bfloat16",
    "double_quant": true,
    "chat_template_kwargs": {},
    "maximum_length": 2048,
    "temperature": 1.0
  }
}
~~~

Every prediction includes the masked source, expected placeholders, all candidate
scores, the chosen gate, and whether the original was used.
For <code>review_required=true</code>, inference injects an exact
<code>NEEDS_REVIEW</code> candidate instead of relying on the model to generate it.
Malformed source LaTeX also produces a complete safety-abstention record, so the
evaluation report counts it as a <code>source_protection_failed</code> violation.

## Evaluation

~~~bash
math-writing-rl evaluate \
  --predictions runs/inference/predictions.jsonl \
  --out runs/inference/metrics.json
~~~

The report includes deterministic fidelity pass rate, copy rate, abstention rate,
original-fallback rate, safety-abstention rate, normalized edit distance, and
violation counts. These metrics cannot measure semantic equivalence or writing
quality. Promotion still requires a
paper-grouped, blinded human test set with mathematical reviewers.

## Reproducibility and operational notes

- Treat collector, alignment, annotation, and processed-dataset directories as
  immutable after use. The data commands write atomically but do not provide
  content-addressed stage resume.
- Archive the exact commands and this repository's commit alongside each dataset.
  The processed manifest hashes the adjudicated source and split settings, but not
  every upstream command or extractor binary.
- Keep the private annotation key and raw annotator IDs access-controlled.
- Do not put the same paper into multiple splits. The builder enforces paper grouping,
  but cross-paper duplicates and common-author leakage require an external audit.
- Do not tune reward weights or promotion thresholds on the test set.
- Do not publish manuscript text or trained weights solely because OpenReview made a
  submission readable. Recheck data, review-text, and model licenses for the intended
  distribution.
- The MIT license in this repository covers its code only. It does not grant rights
  to collected papers, reviews, annotations, base models, adapters, or generated
  artifacts.

## Development

All default checks are offline:

~~~bash
make ci
~~~

Equivalent commands are:

~~~bash
python3 -m compileall -q src tests
PYTHONPATH=src python3 -m unittest discover -s tests -v
make validate-configs
~~~

The GitHub Actions workflow deliberately installs no Python dependencies and enables
Hugging Face offline environment variables. Training smoke tests are not part of CI
because they require large model downloads and accelerator-specific PyTorch builds.
The <code>make ci</code> target runs the offline tests, validates the supported
model/stage pairs, and verifies that restricted DeepSeek generation pairs fail closed.

## Repository layout

~~~text
configs/accelerate/         single- and two-GPU local launch profiles
configs/models/             model identity, tokenizer, and loading presets
configs/train/              SFT, DPO, reward, GRPO, and GRPO smoke presets
docs/annotation.md          human-review protocol and schemas
docs/reward.md              hard-gated reward semantics
docs/training.md            stage and operational training guide
examples/                   synthetic annotation and inference fixtures, aggregate results
src/mathwriting_rl/         data, annotation, fidelity, training, and inference code
tests/                      offline unit tests
.github/workflows/          offline core CI
~~~
