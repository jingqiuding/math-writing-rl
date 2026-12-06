import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mathwriting_rl.io import atomic_write_jsonl, read_jsonl, sha256_file
from mathwriting_rl.protection import protect_latex
from scripts import qwen36_evaluation as evaluation


class RawQwenComparisonTests(unittest.TestCase):
    def test_selector_copy_does_not_hide_generated_edit_or_placeholder_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs.jsonl"
            draft = "Let $G$ be a graph. We now prove the lemma."
            protected = protect_latex(draft)
            sample = {"id": "demo", "group_id": "paper", "draft": draft,
                      "review_required": False, "source_masked": protected.masked,
                      "expected_placeholders": list(protected.placeholders)}
            atomic_write_jsonl(inputs, [sample])
            for name, text in (("base", "We consider a graph. We now prove the lemma."),
                               ("sft", protected.masked.replace("now ", ""))):
                atomic_write_jsonl(root / f"{name}.jsonl", [{
                    **sample, "selected": draft, "candidates": [
                        {"masked": protected.masked, "is_copy": True}, {"masked": text},
                    ],
                }])
            with patch.object(evaluation, "COHORT_SHA256", sha256_file(inputs)), \
                    patch.object(evaluation, "COHORT_SIZE", 1):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    evaluation.prepare(root / "base.jsonl", root / "unused.jsonl")
                evaluation.prepare(inputs, root / "frozen.jsonl")
                self.assertEqual(inputs.read_bytes(), (root / "frozen.jsonl").read_bytes())
                stats = evaluation.compare(inputs, root / "base.jsonl", root / "sft.jsonl",
                                           root / "blind")
            self.assertEqual(stats["base"]["outcomes"], {"invalid_placeholders": 1})
            self.assertEqual(stats["sft"]["outcomes"], {"changed": 1})
            key_path = root / "blind/private-key.jsonl"
            review_path = root / "blind/review.jsonl"
            key, = read_jsonl(key_path)
            task, = read_jsonl(review_path)
            for side in ("A", "B"):
                faithful = key[side] == "sft"
                task[f"{side}_preserves_math"] = faithful
                self.assertEqual("$G$" in task[side], faithful)
                self.assertNotEqual(task[side], draft)
            atomic_write_jsonl(review_path, [task])
            summary = evaluation.score(review_path, key_path, root / "ratings.json")
            self.assertEqual(summary["math_fidelity_by_model"]["base"], {"changes_math": 1})
            self.assertEqual(summary["jointly_faithful_papers"], 0)
            task["A_preserves_math"] = task["B_preserves_math"] = True
            task["writing_preference"] = "B"
            atomic_write_jsonl(review_path, [task])
            summary = evaluation.score(review_path, key_path, root / "ratings.json")
            self.assertEqual(summary["writing_preference_on_jointly_faithful_pairs"], {key["B"]: 1})
            task["A"] = draft
            atomic_write_jsonl(review_path, [task])
            with self.assertRaisesRegex(ValueError, "blinded originals"):
                evaluation.score(review_path, key_path, root / "ratings.json")

    def test_missing_copy_anchor_or_changed_source_raises(self):
        sample = {"id": "one", "draft": "A proof.", "source_masked": "A proof.",
                  "expected_placeholders": []}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions"
            atomic_write_jsonl(path, [{**sample, "selected": sample["draft"],
                                       "candidates": [{"masked": "A proof."}]}])
            with self.assertRaisesRegex(ValueError, "one generated candidate"):
                evaluation.raw_edits(path, {"one": sample})
            with self.assertRaisesRegex(ValueError, "different source"):
                evaluation.raw_edits(path, {"one": {**sample, "draft": "A different proof."}})

    def test_cross_model_names_and_nonanswers_remain_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"id": key, "group_id": key, "draft": "A proof.", "source_masked": "A proof.",
                     "expected_placeholders": [], "review_required": False} for key in ("one", "two")]
            inputs = root / "cohort.jsonl"
            atomic_write_jsonl(inputs, rows)
            for name, answers in (("left", ["", "A clear proof."]),
                                  ("right", ["NEEDS_REVIEW", "A sound proof."])):
                atomic_write_jsonl(root / name, [
                    {**r, "candidates": [{"masked": r["draft"], "is_copy": True}, {"masked": answer}]}
                    for r, answer in zip(rows, answers)
                ])
            with patch.object(evaluation, "COHORT_SHA256", sha256_file(inputs)), \
                    patch.object(evaluation, "COHORT_SIZE", 2):
                stats = evaluation.compare(inputs, root / "left", root / "right", root / "review",
                                           baseline_name="olmo_sft", tuned_name="qwen_base")
            self.assertEqual(stats["olmo_sft"]["outcomes"]["empty"], 1)
            self.assertEqual(stats["qwen_base"]["outcomes"]["abstained"], 1)
            review = root / "review/review.jsonl"
            key = root / "review/private-key.jsonl"
            tasks = list(read_jsonl(review))
            mappings = list(read_jsonl(key))
            self.assertTrue(all({k["A"], k["B"]} == {"olmo_sft", "qwen_base"} for k in mappings))
            for task in tasks:
                if task["id"] == "two":
                    task.update(A_preserves_math=True, B_preserves_math=True, writing_preference="A")
            atomic_write_jsonl(review, tasks)
            summary = evaluation.score(review, key, root / "results.json")
            self.assertEqual(summary["math_fidelity_by_model"]["olmo_sft"]["incomplete"], 1)
            self.assertEqual(summary["math_fidelity_by_model"]["qwen_base"]["abstained"], 1)
            winner = next(k["A"] for k in mappings if k["id"] == "two")
            self.assertEqual(summary["writing_preference_on_jointly_faithful_pairs"], {winner: 1})
            mappings[-1]["B"] = "some_other_model"
            atomic_write_jsonl(key, mappings)
            with self.assertRaisesRegex(ValueError, "invalid comparison key"):
                evaluation.score(review, key, root / "invalid.json")


if __name__ == "__main__":
    unittest.main()
