from __future__ import annotations

from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any

from .fidelity import validate_masked_edit
from .io import atomic_write_json, atomic_write_jsonl, read_jsonl
from .rewards import NEEDS_REVIEW, normalized_edit_distance


def export_editor_comparison(
    baseline: Path, tuned: Path, output: Path, seed: str
) -> dict[str, int]:
    """Blind paired predictions for a reader who can check the original mathematics."""
    def indexed(path: Path) -> dict:
        results = {}
        for row in read_jsonl(path):
            key = row.get("id")
            if not isinstance(key, str) or not key or key in results:
                raise ValueError(f"{path}: expected unique nonempty prediction IDs")
            if not all(isinstance(row.get(k), str) for k in ("draft", "selected")):
                raise ValueError(f"{path}: missing draft or selected edit for {key}")
            results[key] = row
        return results

    base, adapter = indexed(baseline), indexed(tuned)
    if not base or base.keys() != adapter.keys():
        raise ValueError("the prediction files must cover the same nonempty set of IDs")
    rng = Random(seed)
    tasks, answers = [], []
    identical = 0
    for key in sorted(base):
        left, right = base[key], adapter[key]
        if left["draft"] != right["draft"]:
            raise ValueError(f"different source drafts for {key}")
        swap = rng.randrange(2)
        a, b = (right, left) if swap else (left, right)
        identical += int(a["selected"] == b["selected"])
        tasks.append({
            "id": key, "draft": a["draft"], "A": a["selected"], "B": b["selected"],
            "A_preserves_math": None, "B_preserves_math": None, "writing_preference": None,
        })
        answers.append({"id": key, "A": "sft" if swap else "base", "B": "base" if swap else "sft"})
    if output.exists():
        raise FileExistsError(f"choose a new comparison directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "comparison"
        atomic_write_jsonl(stage / "review.jsonl", tasks)
        atomic_write_jsonl(stage / "private-key.jsonl", answers)
        stage.rename(output)
    return {"pairs": len(tasks), "identical_outputs": identical}


def score_predictions(predictions_path: Path, output_path: Path) -> dict[str, Any]:
    count = 0
    fidelity_passes = 0
    copies = 0
    abstentions = 0
    fallback_count = 0
    safety_abstention_count = 0
    edit_distance_sum = 0.0
    violations: Counter[str] = Counter()
    for row in read_jsonl(predictions_path):
        source = row.get("source_masked")
        candidate = row.get("selected_masked")
        placeholders = row.get("expected_placeholders", [])
        if not isinstance(source, str) or not isinstance(candidate, str):
            continue
        count += 1
        fallback_count += int(bool(row.get("used_original_fallback", False)))
        safety_abstention_count += int(bool(row.get("used_safety_abstention", False)))
        if row.get("selection_reason") == "source_protection_failed":
            violations["source_protection_failed"] += 1
        if candidate == NEEDS_REVIEW:
            abstentions += 1
            continue
        result = validate_masked_edit(source, candidate, placeholders)
        fidelity_passes += int(result.passed)
        violations.update(result.reasons)
        copies += int(source == candidate)
        edit_distance_sum += normalized_edit_distance(source, candidate)
    denominator = max(1, count)
    metrics = {
        "examples": count,
        "deterministic_fidelity_pass_rate": fidelity_passes / denominator,
        "copy_rate": copies / denominator,
        "abstention_rate": abstentions / denominator,
        "original_fallback_rate": fallback_count / denominator,
        "safety_abstention_rate": safety_abstention_count / denominator,
        "mean_normalized_edit_distance": edit_distance_sum / denominator,
        "violation_counts": dict(sorted(violations.items())),
        "notice": (
            "Deterministic fidelity is necessary but not semantic equivalence; "
            "use the blinded human test set for promotion."
        ),
    }
    atomic_write_json(output_path, metrics)
    return metrics
