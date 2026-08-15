from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mathwriting_rl.alignment import (
    Paragraph,
    align_paragraphs,
    build_alignment_queue,
    split_pdf_paragraphs,
)
from mathwriting_rl.io import atomic_write_bytes, atomic_write_jsonl, sha256_bytes


class AlignmentTests(unittest.TestCase):
    def test_split_preserves_page_locator(self) -> None:
        text = "A sufficiently long first paragraph for testing.\n\nAnother long paragraph here.\fA third paragraph on page two."
        rows = split_pdf_paragraphs(text, minimum_characters=20)
        self.assertEqual([row.page for row in rows], [1, 1, 2])

    def test_alignment_is_monotonic(self) -> None:
        before = [
            Paragraph("The first statement is written unclearly and needs revision.", 1, 0),
            Paragraph("This paragraph remains exactly the same for alignment.", 1, 1),
            Paragraph("Finally we conclude the proof of the theorem.", 1, 2),
        ]
        after = [
            Paragraph("The first statement needs a clearer formulation.", 1, 0),
            Paragraph("This paragraph remains exactly the same for alignment.", 1, 1),
            Paragraph("Finally, this proves the theorem.", 1, 2),
        ]
        aligned = align_paragraphs(before, after, minimum_similarity=0.35)
        pairs = [(left.ordinal, right.ordinal) for left, right, _ in aligned]
        self.assertEqual(pairs, sorted(pairs))
        self.assertIn((1, 1), pairs)

    def test_alignment_reverifies_resolved_artifact_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collector = root / "collector"
            before_data = b"%PDF-1.7\nbefore"
            after_data = b"%PDF-1.7\nafter"
            before_hash = sha256_bytes(before_data)
            after_hash = sha256_bytes(after_data)
            before_path = collector / "blobs" / f"{before_hash}.pdf"
            after_path = collector / "blobs" / f"{after_hash}.pdf"
            atomic_write_bytes(before_path, before_data)
            atomic_write_bytes(after_path, after_data)
            resolved = root / "resolved.jsonl"
            atomic_write_jsonl(
                resolved,
                [
                    {
                        "schema_version": 1,
                        "candidate_id": "candidate",
                        "paper_id": "paper",
                        "venue_id": "venue",
                        "collector_run": str(collector),
                        "before": {
                            "path": str(before_path),
                            "sha256": before_hash,
                            "field": "pdf",
                        },
                        "after": {
                            "path": str(after_path),
                            "sha256": after_hash,
                            "field": "pdf",
                        },
                    }
                ],
            )

            def extractor(path: Path) -> str:
                if path == before_path:
                    return "This paragraph states the main result in a rather unclear manner."
                return "This paragraph states the main result more clearly and directly."

            first = build_alignment_queue(
                resolved, root / "aligned.jsonl", extractor=extractor
            )
            self.assertEqual(first["failed_pairs"], 0)
            atomic_write_bytes(before_path, b"%PDF-1.7\ntampered")
            second = build_alignment_queue(
                resolved, root / "aligned-after-tamper.jsonl", extractor=extractor
            )
            self.assertEqual(second["failed_pairs"], 1)

    def test_alignment_parameters_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            align_paragraphs([], [], minimum_similarity=1.1)


if __name__ == "__main__":
    unittest.main()
