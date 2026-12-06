from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .io import (
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_bytes,
    read_jsonl,
    sha256_file,
)
from .fidelity import validate_masked_edit
from .protection import ProtectionError, mask_target_from_source, protect_latex


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.90
    validation: float = 0.05
    test: float = 0.05
    seed: str = "math-writing-v1"

    def validate(self) -> None:
        fractions = (self.train, self.validation, self.test)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in fractions
        ):
            raise ValueError("split fractions must be finite numbers")
        if min(fractions) < 0:
            raise ValueError("split fractions must be nonnegative")
        if abs(sum(fractions) - 1.0) > 1e-9:
            raise ValueError("split fractions must sum to one")
        if not isinstance(self.seed, str) or not self.seed:
            raise ValueError("split seed must be a nonempty string")


def assign_split(group_id: str, config: SplitConfig) -> str:
    config.validate()
    if not isinstance(group_id, str) or not group_id:
        raise ValueError("group id must be a nonempty string")
    value = int.from_bytes(
        hashlib.sha256(f"{config.seed}\0{group_id}".encode()).digest()[:8], "big"
    ) / 2**64
    if value < config.train:
        return "train"
    if value < config.train + config.validation:
        return "validation"
    return "test"


def editor_prompt(masked_source: str, mapping_text: str) -> str:
    return (
        "You are a conservative mathematical-writing editor. Improve clarity, flow, "
        "precision, and concision without changing any mathematical claim, assumption, "
        "quantifier, number, citation, reference, label, or locked span. Preserve every "
        "placeholder exactly once and in order. If a safe writing-only edit is impossible, "
        "return exactly NEEDS_REVIEW. Return only the edited paragraph.\n\n"
        f"Draft:\n{masked_source}\n\nLocked spans (read-only):\n{mapping_text}"
    )


def editor_example(
    example_id: str, paper_id: str, before: str, after: str, provenance: Mapping[str, Any]
) -> tuple[dict[str, Any], str]:
    """Encode a revision using the same fidelity checks and prompt used at inference."""
    protected = protect_latex(before)
    target = mask_target_from_source(protected, after)
    fidelity = validate_masked_edit(protected.masked, target, protected.placeholders)
    if not fidelity.passed:
        raise ValueError("deterministic fidelity gate failed: " + ",".join(fidelity.reasons))
    prompt = editor_prompt(protected.masked, protected.mapping_text())
    return {
        "id": example_id,
        "group_id": paper_id,
        "prompt": [{"role": "user", "content": prompt}],
        "source_masked": protected.masked,
        "source_text": before,
        "expected_placeholders": list(protected.placeholders),
        "locked_spans": [span.to_dict() for span in protected.spans],
        "review_required": False,
        "provenance": provenance,
    }, target


def build_training_datasets(
    annotations_path: Path,
    output_dir: Path,
    *,
    split_config: SplitConfig | None = None,
    include_copy_sft: bool = True,
) -> dict[str, Any]:
    splits = split_config or SplitConfig()
    splits.validate()
    source_sha256 = sha256_file(annotations_path)
    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {
        dataset: {split: [] for split in ("train", "validation", "test")}
        for dataset in ("sft", "preference", "reward", "grpo")
    }
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    groups_by_split: dict[str, set[str]] = {
        split: set() for split in ("train", "validation", "test")
    }
    for row in read_jsonl(annotations_path):
        example_id = row.get("example_id")
        paper_id = row.get("paper_id")
        try:
            if not isinstance(example_id, str) or not isinstance(paper_id, str):
                raise ValueError("missing example or paper id")
            if not example_id or not paper_id:
                raise ValueError("example and paper ids must be nonempty")
            if example_id in seen:
                raise ValueError("duplicate example id")
            seen.add(example_id)
            if row.get("schema_version") != 1:
                raise ValueError("unsupported annotation schema")
            annotation = row.get("annotation")
            if not isinstance(annotation, Mapping):
                raise ValueError("annotation policy evidence is missing")
            adjudicated = annotation.get("adjudicated")
            if not isinstance(adjudicated, bool):
                raise ValueError("annotation adjudicated flag must be boolean")
            agreement_count = annotation.get("agreement_count")
            agreement_ok = (
                isinstance(agreement_count, int)
                and not isinstance(agreement_count, bool)
                and agreement_count >= 2
            )
            annotator_hashes = annotation.get("annotator_hashes")
            if (
                not isinstance(annotator_hashes, list)
                or any(not isinstance(value, str) or not value for value in annotator_hashes)
                or len(annotator_hashes) != len(set(annotator_hashes))
            ):
                raise ValueError("distinct annotator-hash evidence is missing")
            if adjudicated:
                if not annotator_hashes:
                    raise ValueError("adjudication has no annotator evidence")
            elif not agreement_ok or len(annotator_hashes) < agreement_count:
                raise ValueError("annotation was neither agreed nor adjudicated")
            if row.get("fidelity") != "equivalent":
                raise ValueError("fidelity is not equivalent")
            preference = row.get("preference")
            if preference not in {"before", "after"}:
                raise ValueError("preference is not binary")
            before = row.get("before_text")
            after = row.get("after_text")
            if not isinstance(before, str) or not isinstance(after, str):
                raise ValueError("passage text is missing")
            if not before.strip() or not after.strip():
                raise ValueError("passage text is empty")
            if before == after:
                raise ValueError("preference alternatives are identical")
            if row.get("review_required") is not False:
                raise ValueError("binary preference conflicts with review_required")
            provenance = row.get("provenance", {})
            if not isinstance(provenance, Mapping):
                raise ValueError("provenance must be an object")

            base, after_masked = editor_example(example_id, paper_id, before, after, provenance)
            before_masked = base["source_masked"]
            chosen = after_masked if preference == "after" else before_masked
            rejected_text = before_masked if preference == "after" else after_masked
            chosen_messages = [{"role": "assistant", "content": chosen}]
            rejected_messages = [{"role": "assistant", "content": rejected_text}]
            split = assign_split(paper_id, splits)
            groups_by_split[split].add(paper_id)
            preference_row = {
                **base,
                "chosen": chosen_messages,
                "rejected": rejected_messages,
                "preference_direction": preference,
            }
            buckets["preference"][split].append(preference_row)
            buckets["reward"][split].append(preference_row)
            buckets["grpo"][split].append(
                {**base, "reference_text": chosen}
            )
            if include_copy_sft or chosen != before_masked:
                buckets["sft"][split].append(
                    {**base, "completion": chosen_messages}
                )
        except (ValueError, ProtectionError) as exc:
            rejected.append({"example_id": example_id, "reason": str(exc)})

    if sha256_file(annotations_path) != source_sha256:
        raise RuntimeError("annotations changed during dataset construction")

    overlap = (
        groups_by_split["train"] & groups_by_split["validation"]
        | groups_by_split["train"] & groups_by_split["test"]
        | groups_by_split["validation"] & groups_by_split["test"]
    )
    if overlap:
        raise AssertionError(f"paper leakage across splits: {sorted(overlap)}")

    return write_training_shards(output_dir, buckets, rejected, splits, {
        "source": str(annotations_path.resolve()), "source_sha256": source_sha256,
    })


def write_training_shards(
    output_dir: Path,
    buckets: dict[str, dict[str, list[dict[str, Any]]]],
    rejected: list[dict[str, Any]],
    splits: SplitConfig,
    source_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {}
    shards: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset, split_rows in buckets.items():
        counts[dataset] = {}
        shards[dataset] = {}
        for split, rows in split_rows.items():
            path = output_dir / dataset / f"{split}.jsonl"
            counts[dataset][split] = atomic_write_jsonl(path, rows)
            shards[dataset][split] = {
                "path": path.relative_to(output_dir).as_posix(),
                "sha256": sha256_file(path),
                "rows": counts[dataset][split],
            }
    rejected_path = output_dir / "rejected.jsonl"
    atomic_write_jsonl(rejected_path, rejected)
    manifest = {
        "schema_version": 1,
        **source_metadata,
        "split": {
            "train": splits.train,
            "validation": splits.validation,
            "test": splits.test,
            "seed": splits.seed,
        },
        "counts": counts,
        "rejected": len(rejected),
        "shards": shards,
        "rejected_shard": {
            "path": rejected_path.relative_to(output_dir).as_posix(),
            "sha256": sha256_file(rejected_path),
            "rows": len(rejected),
        },
    }
    manifest["dataset_fingerprint"] = hashlib.sha256(
        canonical_json_bytes(manifest)
    ).hexdigest()
    atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest
