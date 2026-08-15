from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from mathwriting_rl.annotations import adjudicate_labels, export_blinded_tasks
from mathwriting_rl.datasets import SplitConfig, assign_split, build_training_datasets
from mathwriting_rl.io import atomic_write_jsonl, read_jsonl, sha256_file


class AnnotationDatasetTests(unittest.TestCase):
    def test_blinding_adjudication_and_conversational_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            aligned = root / "aligned.jsonl"
            atomic_write_jsonl(
                aligned,
                [
                    {
                        "schema_version": 1,
                        "example_id": "ex1",
                        "paper_id": "paper1",
                        "before_text": r"This shows that $x=1$ clearly.",
                        "after_text": r"This clearly shows that $x=1$.",
                        "review_evidence": [],
                        "automatic_flags": ["human_fidelity_review_required"],
                        "provenance": {"source": "fixture"},
                    }
                ],
            )
            tasks = root / "tasks.jsonl"
            key = root / "private-key.jsonl"
            export_blinded_tasks(aligned, tasks, key, seed="secret")
            task = next(read_jsonl(tasks))
            self.assertNotIn("before_text", task)
            self.assertNotIn("after_text", task)
            labels = root / "labels.jsonl"
            atomic_write_jsonl(
                labels,
                [
                    {
                        "task_id": task["task_id"],
                        "annotator_id": "one",
                        "fidelity": "equivalent",
                        "preference": "A",
                    },
                    {
                        "task_id": task["task_id"],
                        "annotator_id": "two",
                        "fidelity": "equivalent",
                        "preference": "A",
                    },
                ],
            )
            annotations = root / "annotations.jsonl"
            summary = adjudicate_labels(labels, key, annotations)
            self.assertEqual(summary["accepted"], 1)
            processed = root / "processed"
            manifest = build_training_datasets(
                annotations,
                processed,
                split_config=SplitConfig(train=1.0, validation=0.0, test=0.0),
            )
            self.assertEqual(manifest["counts"]["preference"]["train"], 1)
            preference = next(read_jsonl(processed / "preference" / "train.jsonl"))
            self.assertEqual(preference["prompt"][0]["role"], "user")
            self.assertEqual(preference["chosen"][0]["role"], "assistant")
            self.assertIn("<<MATH_0000>>", preference["source_masked"])
            preference_path = processed / "preference" / "train.jsonl"
            self.assertEqual(
                manifest["shards"]["preference"]["train"]["sha256"],
                sha256_file(preference_path),
            )
            self.assertEqual(
                manifest["rejected_shard"]["sha256"],
                sha256_file(processed / "rejected.jsonl"),
            )

            duplicate_labels = root / "duplicate-labels.jsonl"
            atomic_write_jsonl(
                duplicate_labels,
                [
                    {
                        "task_id": task["task_id"],
                        "annotator_id": "same",
                        "fidelity": "equivalent",
                        "preference": "A",
                    },
                    {
                        "task_id": task["task_id"],
                        "annotator_id": "same",
                        "fidelity": "equivalent",
                        "preference": "A",
                    },
                ],
            )
            with self.assertRaisesRegex(ValueError, "duplicate annotation"):
                adjudicate_labels(
                    duplicate_labels, key, root / "invalid-annotations.jsonl"
                )

    def test_split_is_stable_by_paper(self) -> None:
        config = SplitConfig(seed="fixed")
        first = assign_split("paper", config)
        self.assertEqual(first, assign_split("paper", config))
        with self.assertRaises(ValueError):
            assign_split("paper", SplitConfig(train=math.nan))
        with self.assertRaises(ValueError):
            assign_split("", config)

    def test_dataset_rejects_human_label_that_fails_deterministic_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations = root / "annotations.jsonl"
            atomic_write_jsonl(
                annotations,
                [
                    {
                        "schema_version": 1,
                        "example_id": "changed-number",
                        "paper_id": "paper",
                        "before_text": "The bound is 2 for every input.",
                        "after_text": "The bound is 3 for every input.",
                        "fidelity": "equivalent",
                        "preference": "after",
                        "review_required": False,
                        "annotation": {
                            "agreement_count": 2,
                            "adjudicated": False,
                            "annotator_hashes": ["annotator-one", "annotator-two"],
                        },
                        "provenance": {},
                    }
                ],
            )
            manifest = build_training_datasets(
                annotations,
                root / "processed",
                split_config=SplitConfig(train=1.0, validation=0.0, test=0.0),
            )
            self.assertEqual(manifest["rejected"], 1)
            rejected = next(read_jsonl(root / "processed" / "rejected.jsonl"))
            self.assertIn("number_tokens_changed", rejected["reason"])


if __name__ == "__main__":
    unittest.main()
