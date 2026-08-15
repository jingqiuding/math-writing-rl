# Reward design

The reward is a constrained utility, not a single free-form style score. Mathematical
fidelity and required abstention are hard gates. A style model is consulted only
after those gates pass.

OpenReview does not directly supply this reward. Revision chronology, acceptance,
overall review ratings, and writing-related keywords are weak retrieval signals.
Gold preference rows come only from chronology-blinded human annotation of
mathematically equivalent passages.

## Reward contract

For an ordinary example, let the masked source be <code>x</code>, the generated
candidate be <code>y</code>, the bounded candidate style score be
<code>s(x,y)</code>, the baseline source score be <code>s(x,x)</code>, and normalized
edit distance be <code>d(x,y)</code>. The implemented reward is:

~~~text
if y is exactly NEEDS_REVIEW:
    +1.00 when review_required is true
    -0.25 otherwise

else if review_required is true:
    -2.00

else if y is an exact copy of x:
     0.00

else if a hard fidelity check fails:
    -2.00

else:
    clamp(s(x,y) - s(x,x) - 0.03 * d(x,y), -1.00, +1.00)
~~~

The default values are represented by <code>RewardConfig</code>:

| Field | Default | Meaning |
| --- | ---: | --- |
| <code>invalid_reward</code> | -2.0 | Fidelity failure or unsafe edit |
| <code>correct_review_reward</code> | 1.0 | Correct exact abstention |
| <code>false_review_reward</code> | -0.25 | Unnecessary abstention |
| <code>edit_distance_penalty</code> | 0.03 | Mild penalty for needless rewriting |
| <code>valid_minimum</code> | -1.0 | Lower clamp for a valid edit |
| <code>valid_maximum</code> | 1.0 | Upper clamp for a valid edit |

Validation requires finite values, a nonnegative edit penalty, and the invalid reward
to be below every valid-edit reward. Therefore an arbitrarily high style-model logit
cannot compensate for a failed fidelity gate. Subtracting the source score makes the
learned component a relative style gain rather than an absolute passage-quality
score.

## Protected spans

Before training-dataset construction or inference, supported source constructs are
replaced with ordered placeholders:

~~~text
$x^2$                    -> <<MATH_0000>>
\cite{smith}             -> <<CITE_0000>>
\eqref{main-bound}       -> <<REF_0000>>
\label{theorem:main}     -> <<LABEL_0000>>
~~~

Supported math includes dollar delimiters, <code>\(...\)</code>,
<code>\[...\]</code>, and a fixed set of LaTeX math environments. Supported citation,
reference, and label commands are listed in
<code>src/mathwriting_rl/protection.py</code>.

Dataset targets must contain every original raw locked span byte-for-byte and in the
same order. The target builder then replaces those raw spans with the corresponding
placeholders. A target that drops, duplicates, reorders, or adds a locked LaTeX span
is rejected.

At inference, a candidate must preserve every expected placeholder exactly once and
in order. Only then are the original raw spans restored.

This mechanism is strong for actual LaTeX input. It is much weaker for text extracted
from PDF because <code>pdftotext</code> may no longer contain recognizable LaTeX
delimiters or commands. Human mathematical review remains mandatory for mined data.

## Deterministic fidelity gate

<code>validate_masked_edit</code> applies the following checks:

- no missing, unknown, or duplicate placeholders;
- placeholder order unchanged;
- no new raw or malformed protected LaTeX span;
- identical ordered sequences of number tokens;
- identical ordered sequences of a fixed logic-sensitive vocabulary;
- identical ordered sequences of recognized mathematical symbols;
- identical ordered sequences of remaining raw TeX commands;
- no forbidden control or bidirectional-formatting characters in source or candidate;
  and
- candidate length between 0.55 and 1.80 times source length.

The logic vocabulary includes quantifier, negation, implication, bound, sign, and
necessity/sufficiency words such as all, some, no, not, at most, at least, implies,
necessary, and sufficient.

These checks are intentionally conservative tripwires. They are neither complete nor
a semantic-equivalence proof. They can miss paraphrased content changes and can reject
safe edits that legitimately rephrase logic-sensitive prose. Treat pass/fail metrics
as safety diagnostics, not mathematical correctness scores.

## Style scorers

### Conservative heuristic

When no scorer is supplied, the code uses
<code>ConservativeHeuristicScorer</code>. It penalizes repeated words and repeated
spaces and gives a small bounded signal for reduced sentence-density. Its output is
limited to approximately [-0.25, 0.25].

This heuristic exists for unit tests, pipeline smoke tests, and explicit baseline
experiments. It is not a credible production writing reward. The supplied
<code>grpo-smoke-test.json</code> is the only configuration that intentionally allows
it for GRPO.

### Learned scalar style model

The <code>reward</code> training stage uses TRL's pairwise
<code>RewardTrainer</code> with the generated conversational
<code>prompt</code>, <code>chosen</code>, and <code>rejected</code> rows. Dataset
construction has already required <code>fidelity=equivalent</code>, so the reward
model is trained to distinguish writing preference rather than mathematical validity.

At scoring time, <code>HuggingFaceStyleScorer</code> loads a one-label sequence
classification model and optional PEFT adapter. It converts each scalar logit to:

~~~text
tanh(logit / temperature)
~~~

The result is finite and bounded in [-1, 1]. Temperature must be positive. The
constrained reward scores both the unchanged source and candidate under the same
prompt, then uses candidate score minus source score.

Scoring reproduces reward training's conversational structure: one user prompt
followed by one assistant candidate, rendered with the tokenizer's chat template.
Optional chat-template arguments are passed in both paths. Reserved tokenization
arguments cannot be overridden through that mapping.

Keep mathematical gating outside this learned model. Training a single reward model
on a mixture of elegant faithful edits and obvious mathematical corruptions invites a
shortcut: it may recognize surface corruption without learning writing quality.

## Reward-model training

The supplied configuration trains a LoRA sequence-classification adapter and preserves
the scalar score head:

~~~bash
math-writing-rl train \
  --model-config configs/models/qwen2.5-7b-instruct.json \
  --train-config configs/train/reward-qlora.json
~~~

Important settings in the preset are:

~~~json
{
  "stage": "reward",
  "lora": {
    "enabled": true,
    "r": 16,
    "alpha": 32,
    "target_modules": "all-linear",
    "modules_to_save": ["score"]
  },
  "trainer": {
    "max_length": 2048,
    "center_rewards_coefficient": 0.01
  }
}
~~~

Use a paper-grouped validation set. Evaluate pairwise accuracy, calibration, score
distribution, copy-vs-edit behavior, and performance by venue and issue tag. A high
training pairwise accuracy is not sufficient evidence of reward quality.

## GRPO reward configuration

Production GRPO requires <code>reward.style_model</code>. The configuration validator
rejects a GRPO config without it unless
<code>allow_heuristic_for_smoke_test=true</code>.

~~~json
{
  "reward": {
    "invalid_reward": -2.0,
    "edit_distance_penalty": 0.03,
    "preserve_numbers": true,
    "preserve_logic_tokens": true,
    "allow_heuristic_for_smoke_test": false,
    "style_model": {
      "model_id": "Qwen/Qwen2.5-7B-Instruct",
      "revision": "IMMUTABLE_COMMIT",
      "adapter_path": "runs/reward/adapter",
      "device": "cuda:1",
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
}
~~~

The reward base model and adapter are loaded on the configured device. The supplied
GRPO preset uses 4-bit NF4 loading on <code>cuda:1</code>; quantized models receive an
explicit device map and are not moved afterward. Account for that memory separately
from the policy model. On multi-GPU systems, placing the style model on a different
device is usually easier to reason about than sharing <code>cuda:0</code>. Verify
actual placement and utilization before a long run.

The GRPO function receives generated completions plus these dataset columns:

- <code>source_masked</code>
- <code>expected_placeholders</code>
- <code>review_required</code>
- conversational prompts

The current reward callback returns only scalar rewards to TRL. It does not persist
the detailed gate reason for every online sample. Run the same policy through
inference on a fixed audit set to obtain per-candidate details.

The current callback also recomputes the unchanged source score for each valid
completion rather than caching it across a generation group. Include those additional
reward-model forward passes in throughput estimates.

If every completion in a group is invalid, each may receive the same -2 reward. The
repository does not currently skip that group explicitly. Monitor invalid/fallback
rates frequently and stop if the policy collapses into invalid edits or abstention.

## Inference reward

When <code>math-writing-rl infer</code> receives no reward file, it uses the
heuristic. A provided inference reward file currently configures the learned
<code>style_model</code>; other reward constants retain code defaults:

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

Inference adds the unchanged masked draft to the generated candidate set. It selects
the maximum reward, but for an ordinary example it reverts to the original unless
the best reward reaches <code>--minimum-style-margin</code>. Placeholder restoration
failure also reverts to the original.
When <code>review_required=true</code>, it also adds an exact
<code>NEEDS_REVIEW</code> candidate deterministically. Malformed sources that cannot
be protected become explicit safety-abstention records and remain visible in
evaluation as <code>source_protection_failed</code> violations.

## Evaluation and promotion

Before using a policy beyond research:

- Measure deterministic fidelity, invalid, copy, abstention, original-fallback, and
  safety-abstention rates.
- Compare against the unchanged draft, SFT-only, and SFT+DPO baselines.
- Run blinded human preference review on a paper-grouped held-out test set.
- Require mathematical-equivalence review independently of writing preference.
- Evaluate equations, citations, numbers, negation, quantifiers, definitions, and
  theorem references as separate slices.
- Inspect reward-model preference accuracy on unseen papers and venues.
- Test subtle adversarial edits that preserve surface tokens but change meaning.
- Test very short, very long, malformed-LaTeX, and already-good drafts.
- Verify the model returns <code>NEEDS_REVIEW</code> when editing is unsafe.
- Freeze thresholds before final test evaluation.

Do not promote a model on reward score alone. A learned reward is an optimization
target and can be exploited by the policy.
