import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

from mathwriting_rl.polish_model import LocalEditor


class LocalEditorTests(unittest.TestCase):
    def test_missing_assets_explain_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing"
            editor = LocalEditor(server=path, base=path, adapter=path)
            self.assertFalse(editor.status()["ready"])
            with self.assertRaisesRegex(RuntimeError, "POLISH_ADAPTER_GGUF"):
                editor.generate("This paper studies matchings.")

    def test_restores_math_after_copy_then_revision(self):
        editor = LocalEditor()
        replies = [
            {"tokens": [1]}, {"tokens": [2]},
            {"content": "We now define <<MATH_0000>>.", "stop_type": "eos"},
            {"content": "We define <<MATH_0000>>.", "stop_type": "eos"},
        ]
        with patch.object(editor, "_start"), patch.object(editor, "_request", side_effect=replies):
            self.assertEqual(editor.generate("We now define $G$."), ["We define $G$."])

    def test_abstention_and_broken_placeholders_return_no_candidates(self):
        editor = LocalEditor()
        replies = [
            {"tokens": [1]}, {"tokens": [2]}, {"content": "NEEDS_REVIEW", "stop_type": "eos"},
            {"content": "We define a graph.", "stop_type": "eos"},
        ]
        with patch.object(editor, "_start"), patch.object(editor, "_request", side_effect=replies):
            self.assertEqual(editor.generate("We now define $G$."), [])

    def test_truncated_proposal_is_never_offered(self):
        editor = LocalEditor()
        replies = [{"tokens": [1]}, {"tokens": [2]}, {"content": "Half", "stop_type": "limit"}]
        with patch.object(editor, "_start"), patch.object(editor, "_request", side_effect=replies):
            with self.assertRaisesRegex(RuntimeError, "token limit"):
                editor.generate("Half the vertices are marked.")

    def test_bad_initial_adapter_stops_process_and_exposes_reason(self):
        editor = LocalEditor(server=sys.executable, base=__file__, adapter=__file__)
        with patch("mathwriting_rl.polish_model.socket.socket"), \
                patch("mathwriting_rl.polish_model.subprocess.Popen") as popen, \
                patch.object(editor, "_request", side_effect=[{"status": "ok"}, []]):
            process = popen.return_value
            process.poll.return_value = None
            with self.assertRaisesRegex(RuntimeError, "activate"):
                editor.generate("This paper studies matchings.")
            process.terminate.assert_called_once()
            process.wait.assert_called_once()
            self.assertIn("activate", editor.status()["detail"])


if __name__ == "__main__":
    unittest.main()
