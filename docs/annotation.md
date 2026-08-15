# Annotation protocol

This protocol turns aligned OpenReview passages into human-reviewed preference data.
It is the pipeline's source of reward labels. Neither manuscript chronology, reviewer
sentiment, acceptance, alignment similarity, nor automatic fingerprints are labels.

The core question has two independent parts:

1. Are the two passages mathematically equivalent?
2. If they are equivalent, which is better mathematical writing?

Annotators should answer fidelity before writing preference. A more elegant passage
that changes an assumption, quantifier, definition, bound, conclusion, or proof step
is not a valid positive example.

## Required expertise

At least two independent annotators should review each task. They should be able to
understand the mathematics in context, not merely proofread English. Use an
adjudicator with appropriate subject expertise for disagreements and high-risk
examples.

The exported task contains a paragraph pair and available review evidence, but often
not enough surrounding paper context to establish equivalence. In that case, use
<code>uncertain</code> or request manual review of the source pages. Never infer
equivalence from unchanged-looking formulas alone.

Review evidence can itself mention a revision or requested change. If it reveals
chronology, hide that field during the writing-preference pass or redact only the
chronology cue while retaining an auditable original. The exporter blinds A/B order;
it does not automatically redact free-form reviewer text.

Review evidence is annotation context only. The current adjudicated schema and model
prompt do not carry that text into the generated training examples, so the deployed
editor is not dependent on having a reviewer comment.

## Create blinded tasks

~~~bash
math-writing-rl export-annotations \
  --aligned data/alignment/aligned.jsonl \
  --tasks data/annotation/tasks.jsonl \
  --private-key data/annotation/private-key.jsonl \
  --seed annotation-round-1
~~~

The A/B order is a deterministic SHA-256 function of the seed and example ID.
Changing the seed creates a different blinding assignment and task ID.

The task file contains:

~~~json
{
  "schema_version": 1,
  "task_id": "24-character-id",
  "passage_a": "First blinded passage",
  "passage_b": "Second blinded passage",
  "review_evidence": [],
  "automatic_flags": [
    "pdf_math_parse_ambiguous",
    "human_fidelity_review_required"
  ],
  "instructions": {
    "fidelity": ["content_changed", "equivalent", "uncertain"],
    "preference": ["A", "B", "both_bad", "tie", "uncertain"],
    "required_fields": [
      "task_id",
      "annotator_id",
      "fidelity",
      "preference"
    ]
  }
}
~~~

The private key contains the chronology mapping and full source row:

~~~json
{
  "schema_version": 1,
  "task_id": "24-character-id",
  "example_id": "alignment-example-id",
  "a_side": "after",
  "b_side": "before",
  "source": {},
  "blind_commitment": "sha256"
}
~~~

Do not give this key to annotators. It may contain source paths, venue and paper IDs,
review evidence, and collector provenance. Keep it encrypted or access-controlled,
exclude it from public releases, and back it up because adjudication cannot recover
before/after labels without it.

## Fidelity labels

### equivalent

Choose <code>equivalent</code> only when both passages communicate the same
mathematical content. The change may improve word order, sentence boundaries,
transitions, terminology consistency, or concision, but it must preserve:

- assumptions and scope;
- all, every, some, exists, unique, no, and other quantifiers;
- necessary, sufficient, implication, and equivalence directions;
- negation and exception words;
- numbers, signs, inequalities, constants, indices, and units;
- definitions and symbol meanings;
- theorem, equation, section, figure, and citation references;
- the strength and uncertainty of conclusions; and
- the logical role of each sentence in the argument.

If equivalence depends on omitted context, do not guess.

### content_changed

Choose <code>content_changed</code> for any substantive mathematical or factual
difference, even if the later text is correct or was requested by a reviewer. Examples
include:

- adding or removing an assumption;
- changing every to some, at most to at least, or sufficient to necessary;
- changing a number, bound, sign, variable, definition, or citation;
- strengthening a claim from suggests to proves;
- inserting a new technical argument or experiment;
- repairing an incorrect proof step; or
- deleting a caveat that affects validity.

These rows remain useful for auditing and negative examples outside this repository,
but the dataset builder rejects them from every positive training dataset.

### uncertain

Choose <code>uncertain</code> when the pair cannot be safely classified from the
available context, PDF extraction is damaged, notation is ambiguous, or the
mathematics is outside the annotator's expertise. Uncertainty is a correct label, not
an annotation failure.

## Writing-preference labels

Judge writing only after assessing mathematical fidelity.

### A or B

Choose A or B when one passage is materially better on mathematical-writing grounds:

- clearer logical flow;
- more precise reference resolution;
- less syntactic ambiguity;
- appropriate sentence and paragraph structure;
- concise but complete explanation;
- consistent terminology and notation in prose; and
- fewer grammatical, spelling, or typographical defects.

Do not reward a passage merely because it is later, longer, shorter, more formal, or
closer to a personal stylistic preference. Do not reward newly added technical
content.

### tie

Choose <code>tie</code> when both are acceptable and neither has a meaningful writing
advantage. The current dataset builder does not train on ties.

### both_bad

Choose <code>both_bad</code> when neither passage is a suitable target. Examples
include two unclear renderings, corrupted extraction on both sides, or two versions
that require substantial restructuring. The current dataset builder rejects these
rows.

### uncertain

Choose <code>uncertain</code> when the writing preference cannot be decided reliably,
including when missing context controls which explanation is clearer.

## Optional fields

A label may include:

~~~json
{
  "review_required": true,
  "issue_tags": [
    "quantifier-risk",
    "damaged-pdf-extraction"
  ],
  "notes": "Requires inspection of Equation 4."
}
~~~

Set <code>review_required=true</code> when the desired behavior of a conservative
editor is to output exactly <code>NEEDS_REVIEW</code> rather than edit. Adjudication
preserves this field and includes it in consensus. The current dataset builder rejects
a binary A/B preference when <code>review_required=true</code>; it does not yet build
abstention-training rows. The reward and inference code nevertheless implement the
abstention contract for manually supplied or future datasets.

The code preserves <code>issue_tags</code> in adjudicated output. Free-form
<code>notes</code> are not propagated by the current adjudicator, so archive raw
labels separately if notes matter.

Suggested issue tags include:

- <code>quantifier-risk</code>
- <code>negation-risk</code>
- <code>number-or-bound-change</code>
- <code>definition-change</code>
- <code>reference-change</code>
- <code>new-technical-content</code>
- <code>damaged-pdf-extraction</code>
- <code>insufficient-context</code>
- <code>grammar</code>
- <code>clarity</code>
- <code>organization</code>
- <code>notation-in-prose</code>

Use a controlled vocabulary within one project.

## Label-file format

Store one JSON object per line. Two agreeing independent votes look like:

~~~json
{"task_id":"abc","annotator_id":"reviewer-17","fidelity":"equivalent","preference":"B","review_required":false,"issue_tags":["clarity"]}
{"task_id":"abc","annotator_id":"reviewer-42","fidelity":"equivalent","preference":"B","review_required":false,"issue_tags":["clarity"]}
~~~

The adjudicator enforces one vote per task per annotator and rejects duplicate votes.
Check duplicates before a large import so one malformed task does not stop the whole
command.

Use stable internal annotator IDs in raw labels. Adjudicated output exposes only
12-character SHA-256 prefixes of those IDs, but the raw label file remains sensitive.

## Adjudication

~~~bash
math-writing-rl adjudicate \
  --labels data/annotation/labels.jsonl \
  --private-key data/annotation/private-key.jsonl \
  --out data/annotation/adjudicated.jsonl \
  --minimum-agreement 2
~~~

Without an adjudicator row, the implementation groups votes by the exact triple
<code>(fidelity, preference, review_required)</code>. It accepts a task only when
exactly one vote group reaches the threshold. Multiple qualifying groups remain
unresolved.

An explicit adjudicator can resolve a task:

~~~json
{"task_id":"abc","annotator_id":"senior-reviewer","fidelity":"equivalent","preference":"B","adjudicator":true,"review_required":false,"issue_tags":["clarity"]}
~~~

Exactly zero or one row may be marked as an adjudicator vote. Multiple adjudicator
rows for one task are rejected.

The output canonicalizes A/B back to <code>before</code> or <code>after</code>:

~~~json
{
  "schema_version": 1,
  "example_id": "example-id",
  "task_id": "abc",
  "paper_id": "paper-id",
  "before_text": "Original passage",
  "after_text": "Revised passage",
  "fidelity": "equivalent",
  "preference": "after",
  "review_required": false,
  "issue_tags": ["clarity"],
  "annotation": {
    "agreement_count": 2,
    "adjudicated": false,
    "annotator_hashes": ["...", "..."]
  },
  "provenance": {},
  "automatic_flags": []
}
~~~

Unresolved tasks are written beside the requested output as
<code>unresolved_annotations.jsonl</code>. Resolve them in another label round or
exclude them.

## PDF-specific review

All current OpenReview passage candidates come from <code>pdftotext</code>, not
author-provided LaTeX. Annotators should expect:

- lost superscripts, subscripts, font distinctions, and equation structure;
- ligature and Unicode normalization errors;
- headers, footers, captions, or two-column text merged into paragraphs;
- equations detached from their explanatory sentence;
- hyphenation and line-order artifacts; and
- a displayed formula that appears absent or changed only because extraction differs.

The task's page locators and provenance point back to each PDF version. Inspect both
rendered pages whenever a mathematical symbol or layout may control the judgment.
Automatic number and mathematical-character flags should increase scrutiny, never
replace it.

## Quality-control checklist

Before building datasets:

- Confirm annotators never received the private chronology key.
- Check one vote per annotator per task.
- Require the planned number of independent votes.
- Adjudicate disagreements involving mathematics.
- Audit a random sample of accepted and unresolved tasks against rendered PDFs.
- Measure agreement separately for fidelity and writing preference.
- Inspect accepted rows carrying number or math-character change flags.
- Verify no annotator used acceptance, reviewer scores, or chronology as a shortcut.
- Freeze raw labels, key, code revision, commands, and adjudicated output together.
- Reserve the paper-grouped test split for final evaluation.

## Dataset admission

The builder admits only:

~~~text
fidelity == equivalent
preference in {before, after}
review_required == false
annotation was agreed by at least two reviewers or explicitly adjudicated
deterministic masked-edit fidelity gate passes
~~~

This check is intentional but not self-authenticating: a mislabeled
<code>equivalent</code> row will pass. Dataset quality therefore depends on the review
protocol, independent votes, and adjudication.
