from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from .io import atomic_write_json, atomic_write_jsonl, read_jsonl, sha256_file


FIDELITY_LABELS = {"equivalent", "content_changed", "uncertain"}
PREFERENCE_LABELS = {"A", "B", "tie", "both_bad", "uncertain"}


def _swap(example_id: str, seed: str) -> bool:
    digest = hashlib.sha256(f"{seed}\0{example_id}".encode()).digest()
    return bool(digest[0] & 1)


def export_blinded_tasks(
    aligned_path: Path,
    tasks_path: Path,
    key_path: Path,
    *,
    seed: str,
) -> dict[str, int]:
    if not isinstance(seed, str) or not seed:
        raise ValueError("blinding seed must be a nonempty string")
    tasks: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in read_jsonl(aligned_path):
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or example_id in seen:
            raise ValueError("alignment examples require unique string ids")
        if row.get("schema_version") != 1:
            raise ValueError(f"unsupported alignment schema for {example_id}")
        if not isinstance(row.get("paper_id"), str) or not row["paper_id"]:
            raise ValueError(f"alignment example {example_id} has no paper id")
        if not all(
            isinstance(row.get(field), str) and row[field]
            for field in ("before_text", "after_text")
        ):
            raise ValueError(f"alignment example {example_id} has missing passage text")
        seen.add(example_id)
        swap = _swap(example_id, seed)
        a_side, b_side = ("after", "before") if swap else ("before", "after")
        task_id = hashlib.sha256(f"blind-v1\0{seed}\0{example_id}".encode()).hexdigest()[:24]
        tasks.append(
            {
                "schema_version": 1,
                "task_id": task_id,
                "passage_a": row[f"{a_side}_text"],
                "passage_b": row[f"{b_side}_text"],
                "review_evidence": row.get("review_evidence", []),
                "automatic_flags": row.get("automatic_flags", []),
                "instructions": {
                    "fidelity": sorted(FIDELITY_LABELS),
                    "preference": sorted(PREFERENCE_LABELS),
                    "required_fields": [
                        "task_id",
                        "annotator_id",
                        "fidelity",
                        "preference",
                    ],
                },
            }
        )
        keys.append(
            {
                "schema_version": 1,
                "task_id": task_id,
                "example_id": example_id,
                "a_side": a_side,
                "b_side": b_side,
                "source": row,
                "blind_commitment": hashlib.sha256(
                    f"{task_id}\0{a_side}\0{b_side}\0{seed}".encode()
                ).hexdigest(),
            }
        )
    atomic_write_jsonl(tasks_path, tasks)
    atomic_write_jsonl(key_path, keys)
    summary = {"tasks": len(tasks)}
    atomic_write_json(tasks_path.with_suffix(".summary.json"), summary)
    return summary


def adjudicate_labels(
    labels_path: Path,
    key_path: Path,
    output_path: Path,
    *,
    minimum_agreement: int = 2,
) -> dict[str, int]:
    if not isinstance(minimum_agreement, int) or isinstance(minimum_agreement, bool):
        raise ValueError("minimum_agreement must be an integer")
    if minimum_agreement < 2:
        raise ValueError("minimum_agreement must be at least two")
    key: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(key_path):
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("annotation key has a missing task id")
        if task_id in key:
            raise ValueError(f"duplicate annotation key task {task_id}")
        if row.get("a_side") not in {"before", "after"} or row.get("b_side") not in {
            "before",
            "after",
        } or row.get("a_side") == row.get("b_side"):
            raise ValueError(f"invalid blinded side mapping for {task_id}")
        key[task_id] = row
    labels: dict[str, list[dict[str, Any]]] = defaultdict(list)
    annotators_by_task: dict[str, set[str]] = defaultdict(set)
    for label in read_jsonl(labels_path):
        task_id = label.get("task_id")
        if task_id not in key:
            raise ValueError(f"unknown annotation task {task_id}")
        if label.get("fidelity") not in FIDELITY_LABELS:
            raise ValueError(f"invalid fidelity label for {task_id}")
        if label.get("preference") not in PREFERENCE_LABELS:
            raise ValueError(f"invalid preference label for {task_id}")
        annotator_id = label.get("annotator_id")
        if not isinstance(annotator_id, str) or not annotator_id:
            raise ValueError(f"missing annotator id for {task_id}")
        if annotator_id in annotators_by_task[task_id]:
            raise ValueError(f"duplicate annotation by {annotator_id} for {task_id}")
        annotators_by_task[task_id].add(annotator_id)
        if "adjudicator" in label and not isinstance(label["adjudicator"], bool):
            raise ValueError(f"adjudicator flag must be boolean for {task_id}")
        if "review_required" in label and not isinstance(
            label["review_required"], bool
        ):
            raise ValueError(f"review_required must be boolean for {task_id}")
        issue_tags = label.get("issue_tags", [])
        if not isinstance(issue_tags, list) or any(
            not isinstance(tag, str) or not tag for tag in issue_tags
        ):
            raise ValueError(f"issue_tags must be a list of strings for {task_id}")
        labels[task_id].append(label)

    accepted: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for task_id, task_key in key.items():
        task_labels = labels.get(task_id, [])
        adjudicators = [label for label in task_labels if label.get("adjudicator") is True]
        if len(adjudicators) > 1:
            raise ValueError(f"multiple adjudicator labels for {task_id}")
        selected: Mapping[str, Any] | None = adjudicators[0] if adjudicators else None
        if selected is None:
            votes: dict[tuple[str, str, bool], list[Mapping[str, Any]]] = defaultdict(list)
            for label in task_labels:
                votes[
                    (
                        label["fidelity"],
                        label["preference"],
                        bool(label.get("review_required", False)),
                    )
                ].append(label)
            winners = [items for items in votes.values() if len(items) >= minimum_agreement]
            if len(winners) == 1:
                selected = winners[0][0]
        if selected is None:
            unresolved.append(
                {"task_id": task_id, "reason": "insufficient_or_conflicting_labels"}
            )
            continue
        source = task_key["source"]
        preference = selected["preference"]
        if preference in {"A", "B"}:
            preferred_side = task_key["a_side"] if preference == "A" else task_key["b_side"]
            canonical_preference = preferred_side
        else:
            canonical_preference = preference
        accepted.append(
            {
                "schema_version": 1,
                "example_id": task_key["example_id"],
                "task_id": task_id,
                "paper_id": source["paper_id"],
                "before_text": source["before_text"],
                "after_text": source["after_text"],
                "fidelity": selected["fidelity"],
                "preference": canonical_preference,
                "review_required": bool(selected.get("review_required", False)),
                "issue_tags": selected.get("issue_tags", []),
                "annotation": {
                    "agreement_count": sum(
                        label["fidelity"] == selected["fidelity"]
                        and label["preference"] == selected["preference"]
                        and bool(label.get("review_required", False))
                        == bool(selected.get("review_required", False))
                        for label in task_labels
                    ),
                    "adjudicated": bool(adjudicators),
                    "annotator_hashes": sorted(
                        hashlib.sha256(label["annotator_id"].encode()).hexdigest()[:12]
                        for label in task_labels
                    ),
                },
                "provenance": source.get("provenance", {}),
                "automatic_flags": source.get("automatic_flags", []),
            }
        )
    atomic_write_jsonl(output_path, accepted)
    atomic_write_jsonl(output_path.with_name("unresolved_annotations.jsonl"), unresolved)
    summary = {"accepted": len(accepted), "unresolved": len(unresolved)}
    atomic_write_json(output_path.with_suffix(".summary.json"), summary)
    return summary
