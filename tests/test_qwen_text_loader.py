import importlib.util
import tempfile
import unittest
from unittest.mock import MagicMock

from mathwriting_rl.config import ModelConfig
from mathwriting_rl.inference import generate_candidates
from mathwriting_rl.model_loading import load_causal_editor


class QwenGenerationTests(unittest.TestCase):
    def test_non_thinking_template_and_both_native_stop_ids(self):
        editor, tokenizer, torch = MagicMock(), MagicMock(), MagicMock()
        tokenizer.eos_token_id = 248046
        editor.generation_config.eos_token_id = [248046, 248044]
        tokenizer.apply_chat_template.return_value = {"input_ids": MagicMock()}
        config = ModelConfig(schema_version=1, model_id="test", name="test", revision="pinned",
                             family="qwen3_5", license="Apache-2.0",
                             chat_template_kwargs={"enable_thinking": False})
        generate_candidates(editor, tokenizer, torch, config, "Polish.", maximum_new_tokens=8)
        self.assertIs(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"], False)
        self.assertEqual(editor.generate.call_args.kwargs["eos_token_id"], [248046, 248044])


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
                     "requires the training extra")
class QwenTextLoaderTests(unittest.TestCase):
    def test_loads_every_multimodal_decoder_weight_without_the_vision_tower(self):
        import torch
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        # Two layers exercise both DeltaNet and ordinary attention without downloading weights.
        multimodal = Qwen3_5ForConditionalGeneration(Qwen3_5Config(
            text_config=dict(
                vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=1, num_key_value_heads=1, head_dim=32,
                layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=8,
                linear_value_head_dim=8, rope_parameters=dict(
                    rope_type="default", rope_theta=10000.0, partial_rotary_factor=1.0,
                    mrope_section=[4, 6, 6],
                ),
            ),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=1,
                               out_hidden_size=16, num_position_embeddings=16),
        ))
        with tempfile.TemporaryDirectory() as directory:
            multimodal.save_pretrained(directory)
            config = ModelConfig(schema_version=1, model_id=directory, name="tiny",
                                 revision="local", family="qwen3_5", license="Apache-2.0")
            text = load_causal_editor(config, dtype=torch.float32)
        expected = multimodal.model.language_model.state_dict()
        self.assertEqual(text.model.state_dict().keys(), expected.keys())
        for name, tensor in text.model.state_dict().items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
        torch.testing.assert_close(text.lm_head.weight, multimodal.lm_head.weight, rtol=0, atol=0)
        self.assertFalse(any("visual" in name for name, _ in text.named_parameters()))
