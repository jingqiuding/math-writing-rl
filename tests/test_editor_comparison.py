import tempfile
import unittest
from pathlib import Path

from mathwriting_rl.evaluation import export_editor_comparison
from mathwriting_rl.io import atomic_write_jsonl, read_jsonl


class EditorComparisonTests(unittest.TestCase):
    def test_pair_by_id_and_recover_assignments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, tuned = root / "base", root / "tuned"
            inputs = [{"id": str(i), "draft": f"draft {i}", "selected": "original"} for i in range(3)]
            atomic_write_jsonl(base, inputs)
            atomic_write_jsonl(tuned, [{**r, "selected": "revision"} for r in reversed(inputs)])
            output = root / "blind"
            report = export_editor_comparison(base, tuned, output, "exam")
            self.assertEqual(report, {"pairs": 3, "identical_outputs": 0})
            for task, key in zip(read_jsonl(output / "review.jsonl"), read_jsonl(output / "private-key.jsonl"), strict=True):
                self.assertEqual(task["id"], key["id"])
                self.assertEqual(task["A"], "original" if key["A"] == "base" else "revision")
                self.assertEqual(task["draft"], f"draft {task['id']}")

    def test_mismatched_drafts_are_rejected_before_publishing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"id": "paper", "draft": "draft", "selected": "edit"}
            atomic_write_jsonl(root / "a", [row])
            atomic_write_jsonl(root / "b", [{**row, "draft": "different draft"}])
            with self.assertRaisesRegex(ValueError, "different source drafts"):
                export_editor_comparison(root / "a", root / "b", root / "blind", "exam")
            self.assertFalse((root / "blind").exists())
