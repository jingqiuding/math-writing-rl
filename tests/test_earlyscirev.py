import tempfile
import unittest
from pathlib import Path

from mathwriting_rl.annotations import export_blinded_tasks
from mathwriting_rl.config import TrainConfig
from mathwriting_rl.datasets import SplitConfig, assign_split
from mathwriting_rl.earlyscirev import paper_from_paragraph, prepare_earlyscirev
from mathwriting_rl.io import atomic_write_jsonl, read_jsonl
from mathwriting_rl.train import _verified_dataset_inputs


class EarlySciRevTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.revisions = self.root / "revisions.jsonl"
        self.metadata = self.root / "metadata.jsonl"
        config = SplitConfig(train=0.8, validation=0.1, test=0.1, seed="tcs-writing-v1")
        self.ids = {}
        for i in range(100):
            paper = f"2001.{i:05d}"
            self.ids.setdefault(assign_split(paper, config), paper)
        theory = self.ids["train"]
        other = "2201.00001"
        rows = [
            self.row(theory + "v1", ["This implies that $x=y$.", "This proves that $x=y$."], "It follows that $x=y$."),
            self.row(theory + "v2", ["This implies that $x=y$."], "It follows that $x=y$."),
            self.row(theory, ["It follows that $x=y$."], "It follows that $x>y$."),
            self.row(theory, ["Equation [EQUATION] gives the bound."], "[EQUATION] yields the bound."),
            self.row(self.ids["test"], ["We now derive the bound."], "We derive the bound."),
            self.row(self.ids["validation"], ["We now state the lemma."], "We state the lemma."),
            self.row(other, ["We now show the result."], "We show the result."),
        ]
        atomic_write_jsonl(self.revisions, rows)
        atomic_write_jsonl(self.metadata, [
            *({"id": p, "categories": "math.CO cs.DS"} for p in self.ids.values()),
            {"id": other, "categories": "cs.CV"},
        ])

    @staticmethod
    def row(paper, drafts, target):
        return {"id_parag": paper + "-deadbeef_1", "candidate_comments": drafts, "final_parag": target}

    def prepare(self, output, **kwargs):
        return prepare_earlyscirev(self.revisions, self.metadata, output, categories=["cs.DS"], **kwargs)

    def test_subject_join_dedup_paper_split_and_verified_training_manifest(self):
        out = self.root / "prepared"
        summary = self.prepare(out, author_targets=True)
        # The first draft changes a logic token ("implies") and the equation edit fails.
        self.assertEqual(summary["sft_pairs"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(summary["duplicate_pairs"], 1)
        row = next(read_jsonl(out / "sft/train.jsonl"))
        self.assertEqual(row["group_id"], self.ids["train"])
        self.assertEqual(row["provenance"]["candidate_index"], 1)
        self.assertEqual(row["completion"][0]["role"], "assistant")
        self.assertIn("<<MATH_0000>>", row["completion"][0]["content"])
        self.assertFalse((out / "preference").exists())
        config = TrainConfig(schema_version=1, stage="sft", dataset_dir=str(out), output_dir="unused")
        self.assertEqual(_verified_dataset_inputs(config)[2:4], (1, 1))
        self.assertEqual(paper_from_paragraph("hep-th/0100001v2-abcd_5"), "hep-th/0100001")

    def test_review_only_and_upstream_missing_equation(self):
        out = self.root / "review"
        self.prepare(out)
        self.assertFalse((out / "manifest.json").exists())
        tasks = self.root / "tasks.jsonl"
        export_blinded_tasks(out / "candidates.jsonl", tasks, self.root / "keys.jsonl", seed="audit")
        self.assertEqual(len(list(read_jsonl(tasks))), 5)
        self.assertEqual(next(read_jsonl(out / "rejected.jsonl"))["reason"], "upstream_equation_removed")
        with self.assertRaises(FileExistsError):
            self.prepare(out)

    def test_draft_or_target_repeated_in_another_paper_is_excluded_from_sft(self):
        rows = list(read_jsonl(self.revisions))
        rows.extend([
            self.row(self.ids["train"], ["The algorithm scans the array."], "The algorithm reads the array."),
            self.row(self.ids["test"], ["The algorithm reads  the array."], "The algorithm visits the array."),
        ])
        atomic_write_jsonl(self.revisions, rows)
        out = self.root / "deduplicated"
        summary = self.prepare(out, author_targets=True)
        self.assertEqual(summary["cross_paper_repeated_pairs"], 2)
        self.assertEqual(summary["sft_pairs"], {"train": 1, "validation": 1, "test": 1})

    def test_wrong_release_or_no_matches_does_not_publish_a_dataset(self):
        out = self.root / "prepared"
        with self.assertRaisesRegex(ValueError, "no usable revision pairs"):
            prepare_earlyscirev(self.revisions, self.metadata, out, categories=["cs.GT"])
        atomic_write_jsonl(self.revisions, [{"paragraph": "human annotation release"}])
        with self.assertRaisesRegex(ValueError, "id_parag"):
            self.prepare(out)
        self.assertFalse(out.exists())
