import unittest
from unittest.mock import Mock

from scripts.check_qwen36_inputs import audit_split


class QwenPreflightTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "one", "group_id": "paper",
            "prompt": [{"role": "user", "content": "Draft"}],
            "completion": [{"role": "assistant", "content": "Edit"}],
        }
        self.tokenizer = Mock(eos_token_id=7)
        self.tokenizer.decode.return_value = "Edit"
        self.tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: {
            "input_ids": [1, 2] if len(messages) == 1 else [1, 2, 3, 7, 4]
        }

    def test_partial_target_eos_and_post_eos_newline(self):
        for budget, no_tokens, lost_eos in [(2, 1, 1), (3, 0, 1), (4, 0, 0)]:
            with self.subTest(budget=budget):
                stats = audit_split([self.row], self.tokenizer, budget)
                self.assertEqual(stats["zero_target_rows"], no_tokens)
                self.assertEqual(stats["truncated_targets"], lost_eos)
                self.assertEqual(stats["longest_row_id"], "one")

    def test_mismatched_training_and_inference_boundaries_abort(self):
        self.tokenizer.apply_chat_template.side_effect = [
            {"input_ids": [1, 2]}, {"input_ids": [1, 3, 4, 7]},
        ]
        with self.assertRaisesRegex(ValueError, "prefixes differ"):
            audit_split([self.row], self.tokenizer, 12)
