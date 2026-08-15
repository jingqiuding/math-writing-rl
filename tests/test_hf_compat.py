from __future__ import annotations

import dataclasses
import hashlib
import math
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from mathwriting_rl.config import (
    ModelConfig,
    TrainConfig,
    config_fingerprint,
    validate_model_stage,
)
from mathwriting_rl.inference import edit_jsonl
from mathwriting_rl.io import (
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_bytes,
    sha256_file,
)
from mathwriting_rl.style_model import HuggingFaceStyleScorer
from mathwriting_rl.train import (
    _attach_chat_template_kwargs,
    _normalize_empty_evaluation,
    _verified_dataset_inputs,
)


def _model_config() -> ModelConfig:
    return ModelConfig(
        schema_version=1,
        name="test",
        model_id="org/model",
        revision="revision",
        family="qwen2",
        license="Apache-2.0",
    )


def _train_config(**overrides: object) -> TrainConfig:
    values = {
        "schema_version": 1,
        "stage": "sft",
        "dataset_dir": "data",
        "output_dir": "run",
        "quantization": {"enabled": False},
        "lora": {"enabled": True},
    }
    values.update(overrides)
    return TrainConfig(**values)


class ConfigCompatibilityTests(unittest.TestCase):
    def test_checkpoint_selection_is_not_part_of_run_fingerprint(self) -> None:
        initial = _train_config(resume_from_checkpoint=None)
        resume_latest = dataclasses.replace(initial, resume_from_checkpoint=True)
        resume_path = dataclasses.replace(
            initial, resume_from_checkpoint="run/checkpoints/checkpoint-20"
        )
        fingerprint = config_fingerprint(_model_config(), initial)
        self.assertEqual(fingerprint, config_fingerprint(_model_config(), resume_latest))
        self.assertEqual(fingerprint, config_fingerprint(_model_config(), resume_path))
        changed = dataclasses.replace(initial, trainer={"learning_rate": 1e-4})
        self.assertNotEqual(fingerprint, config_fingerprint(_model_config(), changed))

    def test_grpo_divisibility_includes_gradient_accumulation(self) -> None:
        valid = _train_config(
            stage="grpo",
            trainer={
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 4,
                "world_size_hint": 1,
                "num_generations": 4,
            },
            reward={"allow_heuristic_for_smoke_test": True},
        )
        valid.validate()
        invalid = dataclasses.replace(
            valid,
            trainer={
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 2,
                "world_size_hint": 1,
                "num_generations": 4,
            },
        )
        with self.assertRaisesRegex(ValueError, "effective batch"):
            invalid.validate()

    def test_quantized_training_requires_trainable_adapter_parameters(self) -> None:
        config = _train_config(
            quantization={"enabled": True, "bits": 4},
            lora={"enabled": False},
        )
        with self.assertRaisesRegex(ValueError, "requires LoRA"):
            config.validate()

    def test_model_config_rejects_chat_template_call_overrides(self) -> None:
        config = dataclasses.replace(
            _model_config(), chat_template_kwargs={"tokenize": False}
        )
        with self.assertRaisesRegex(ValueError, "reserved chat_template_kwargs"):
            config.validate()

    def test_reasoning_only_preset_rejects_direct_generation_stages(self) -> None:
        model = dataclasses.replace(
            _model_config(), supports_direct_generation=False
        )
        validate_model_stage(model, "sft")
        validate_model_stage(model, "dpo")
        validate_model_stage(model, "reward")
        with self.assertRaisesRegex(ValueError, "does not support direct grpo"):
            validate_model_stage(model, "grpo")
        with self.assertRaisesRegex(ValueError, "does not support direct inference"):
            validate_model_stage(model, "inference")

    def test_chat_template_kwargs_are_attached_to_offline_examples(self) -> None:
        class FakeDataset:
            row: dict[str, object] | None = None

            def map(self, function, *, desc: str):
                self.row = function({"prompt": []})
                self.desc = desc
                return self

        dataset = FakeDataset()
        result = _attach_chat_template_kwargs(dataset, {"enable_thinking": False})
        self.assertIs(result, dataset)
        self.assertEqual(
            dataset.row,
            {"chat_template_kwargs": {"enable_thinking": False}},
        )

    def test_empty_validation_disables_evaluation(self) -> None:
        trainer = {"eval_strategy": "steps", "eval_steps": 10}
        _normalize_empty_evaluation(trainer, has_eval_dataset=False)
        self.assertEqual(trainer["eval_strategy"], "no")
        self.assertFalse(trainer["do_eval"])
        self.assertNotIn("eval_steps", trainer)
        with self.assertRaisesRegex(ValueError, "load_best_model_at_end"):
            _normalize_empty_evaluation(
                {"load_best_model_at_end": True}, has_eval_dataset=False
            )

    def test_training_rejects_tampered_processed_shard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_path = root / "sft" / "train.jsonl"
            validation_path = root / "sft" / "validation.jsonl"
            row = {"prompt": "draft", "completion": "revision"}
            atomic_write_jsonl(train_path, [row])
            atomic_write_jsonl(validation_path, [])
            manifest = {
                "schema_version": 1,
                "counts": {
                    "sft": {"train": 1, "validation": 0, "test": 0}
                },
                "shards": {
                    "sft": {
                        "train": {
                            "path": "sft/train.jsonl",
                            "sha256": sha256_file(train_path),
                            "rows": 1,
                        },
                        "validation": {
                            "path": "sft/validation.jsonl",
                            "sha256": sha256_file(validation_path),
                            "rows": 0,
                        },
                    }
                },
            }
            manifest["dataset_fingerprint"] = hashlib.sha256(
                canonical_json_bytes(manifest)
            ).hexdigest()
            atomic_write_json(root / "manifest.json", manifest)
            config = _train_config(dataset_dir=str(root))
            _, _, train_count, validation_count, _ = _verified_dataset_inputs(
                config
            )
            self.assertEqual((train_count, validation_count), (1, 0))

            atomic_write_jsonl(train_path, [row, row])
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                _verified_dataset_inputs(config)

    def test_inference_rejects_invalid_generation_controls_before_loading(self) -> None:
        base = {
            "model_config_path": Path("missing-model.json"),
            "input_path": Path("missing-input.jsonl"),
            "output_path": Path("unused.jsonl"),
        }
        with self.assertRaisesRegex(ValueError, "maximum_new_tokens"):
            edit_jsonl(**base, maximum_new_tokens=0)
        with self.assertRaisesRegex(ValueError, "temperature"):
            edit_jsonl(**base, temperature=math.nan)
        with self.assertRaisesRegex(ValueError, "minimum_style_margin"):
            edit_jsonl(**base, minimum_style_margin=-0.1)


class _FakeTensor:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value
        self.devices: list[object] = []

    def to(self, device: object) -> "_FakeTensor":
        self.devices.append(device)
        return self

    def reshape(self, *_shape: int) -> "_FakeTensor":
        return self

    def __getitem__(self, _index: int) -> "_FakeTensor":
        return self

    def item(self) -> float:
        return self.value


class StyleScorerCompatibilityTests(unittest.TestCase):
    def test_quantized_adapter_uses_reward_training_chat_structure(self) -> None:
        state: dict[str, object] = {}

        class FakeTokenizer:
            pad_token = None
            eos_token = "<eos>"
            pad_token_id = 7

            def apply_chat_template(self, messages, **kwargs):
                state["messages"] = messages
                state["chat_kwargs"] = kwargs
                return {
                    "input_ids": _FakeTensor(),
                    "attention_mask": _FakeTensor(),
                }

        tokenizer = FakeTokenizer()

        class AutoTokenizer:
            @classmethod
            def from_pretrained(cls, *_args, **kwargs):
                state["tokenizer_kwargs"] = kwargs
                return tokenizer

        class FakeModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(pad_token_id=None)
                self.to_calls: list[object] = []

            def to(self, device: object) -> "FakeModel":
                self.to_calls.append(device)
                return self

            def eval(self) -> "FakeModel":
                return self

            def __call__(self, **_kwargs):
                return types.SimpleNamespace(logits=_FakeTensor(2.0))

        base_model = FakeModel()

        class AutoModelForSequenceClassification:
            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs):
                state["model_id"] = model_id
                state["model_kwargs"] = kwargs
                return base_model

        class BitsAndBytesConfig:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

        class PeftModel:
            @classmethod
            def from_pretrained(cls, model, adapter_path: str):
                state["adapter_path"] = adapter_path
                return model

        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "float32"
        fake_torch.float16 = "float16"
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.device = lambda value: value
        fake_torch.inference_mode = nullcontext
        fake_torch.ones_like = lambda _value: _FakeTensor()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForSequenceClassification = (
            AutoModelForSequenceClassification
        )
        fake_transformers.AutoTokenizer = AutoTokenizer
        fake_transformers.BitsAndBytesConfig = BitsAndBytesConfig

        fake_peft = types.ModuleType("peft")
        fake_peft.PeftModel = PeftModel

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "peft": fake_peft,
            },
        ):
            scorer = HuggingFaceStyleScorer(
                "org/reward-model",
                revision="commit",
                adapter_path="reward-adapter",
                device="cuda:1",
                dtype="bfloat16",
                load_in_4bit=True,
                compute_dtype="bfloat16",
                chat_template_kwargs={"enable_thinking": False},
            )
            value = scorer.score("draft", "polished", "editor prompt")

        self.assertAlmostEqual(value, math.tanh(2.0))
        self.assertEqual(
            state["messages"],
            [
                {"role": "user", "content": "editor prompt"},
                {"role": "assistant", "content": "polished"},
            ],
        )
        chat_kwargs = state["chat_kwargs"]
        self.assertFalse(chat_kwargs["add_generation_prompt"])
        self.assertFalse(chat_kwargs["enable_thinking"])
        model_kwargs = state["model_kwargs"]
        self.assertEqual(model_kwargs["device_map"], {"": "cuda:1"})
        self.assertEqual(model_kwargs["dtype"], "bfloat16")
        self.assertEqual(state["adapter_path"], "reward-adapter")
        self.assertEqual(base_model.config.pad_token_id, 7)
        self.assertFalse(base_model.to_calls)


if __name__ == "__main__":
    unittest.main()
