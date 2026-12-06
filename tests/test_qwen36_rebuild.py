import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import rebuild_qwen36_inputs as recipe


class QwenRebuildTests(unittest.TestCase):
    def test_evaluation_record_uses_only_draft_and_editing_metadata(self):
        row = {
            "id": "example", "group_id": "paper", "source_text": "Draft",
            "source_masked": "Draft", "locked_spans": [], "expected_placeholders": [],
            "provenance": {"title": "Test"}, "completion": [{"content": "Author revision"}],
        }
        self.assertEqual(recipe.cohort_record(row), {
            "id": "example", "group_id": "paper", "draft": "Draft",
            "source_masked": "Draft", "locked_spans": [], "expected_placeholders": [],
            "review_required": False,
        })

    def test_checksum_failure_does_not_publish_or_overwrite_input(self):
        name = "raw.jsonl"
        digest = hashlib.sha256(b"original").hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(recipe.SOURCES, {name: ("upstream", digest)}):
            raw_dir = Path(tmp)
            with patch.object(recipe, "urlopen", return_value=io.BytesIO(b"wrong")):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    recipe.get_source(raw_dir, name, download=True)
            self.assertFalse((raw_dir / name).exists())
            (raw_dir / name).write_bytes(b"existing")
            with patch.object(recipe, "urlopen") as fetch:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    recipe.get_source(raw_dir, name, download=True)
                fetch.assert_not_called()
            self.assertEqual((raw_dir / name).read_bytes(), b"existing")
