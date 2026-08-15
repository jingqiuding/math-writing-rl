from __future__ import annotations

import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from mathwriting_rl.config import ModelConfig
from mathwriting_rl.evaluation import score_predictions
from mathwriting_rl.inference import edit_jsonl
from mathwriting_rl.io import atomic_write_jsonl, read_json, read_jsonl
from mathwriting_rl.rewards import NEEDS_REVIEW


def _model_config() -> ModelConfig:
    return ModelConfig(
        schema_version=1,
        name="test",
        model_id="org/model",
        revision="immutable-revision",
        family="qwen2",
        license="Apache-2.0",
    )


class _FakeTensor:
    shape = (1, 2)

    def to(self, _device: object) -> "_FakeTensor":
        return self

    def __getitem__(self, _index: object) -> "_FakeTensor":
        return self


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, decoded: list[str]) -> None:
        self.decoded = decoded

    def apply_chat_template(
        self, *_args: object, **_kwargs: object
    ) -> dict[str, _FakeTensor]:
        return {"input_ids": _FakeTensor(), "attention_mask": _FakeTensor()}

    def batch_decode(self, *_args: object, **_kwargs: object) -> list[str]:
        return self.decoded


class _FakeEditor:
    def get_input_embeddings(self) -> object:
        return types.SimpleNamespace(weight=types.SimpleNamespace(device="cpu"))

    def generate(self, **_kwargs: object) -> _FakeTensor:
        return _FakeTensor()


class InferenceEvaluationTests(unittest.TestCase):
    def test_source_protection_failure_is_evaluable_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "drafts.jsonl"
            predictions = root / "predictions.jsonl"
            metrics_path = root / "metrics.json"
            atomic_write_jsonl(
                source,
                [{"id": "broken", "draft": "Suppose $x is positive."}],
            )

            with (
                patch(
                    "mathwriting_rl.inference.load_model_config",
                    return_value=_model_config(),
                ),
                patch(
                    "mathwriting_rl.inference._load_editor",
                    return_value=(object(), object(), object()),
                ),
            ):
                summary = edit_jsonl(
                    model_config_path=root / "model.json",
                    input_path=source,
                    output_path=predictions,
                )

            prediction = list(read_jsonl(predictions))[0]
            for field in (
                "source_masked",
                "expected_placeholders",
                "selected_masked",
                "selected",
                "selected_reward",
                "selection_reason",
                "used_original_fallback",
                "used_safety_abstention",
                "candidates",
            ):
                self.assertIn(field, prediction)
            self.assertEqual(prediction["selected_masked"], NEEDS_REVIEW)
            self.assertFalse(prediction["used_original_fallback"])
            self.assertTrue(prediction["used_safety_abstention"])
            self.assertEqual(
                summary,
                {
                    "examples": 1,
                    "original_fallbacks": 0,
                    "safety_abstentions": 1,
                },
            )

            metrics = score_predictions(predictions, metrics_path)
            self.assertEqual(metrics["examples"], 1)
            self.assertEqual(metrics["abstention_rate"], 1.0)
            self.assertEqual(metrics["original_fallback_rate"], 0.0)
            self.assertEqual(metrics["safety_abstention_rate"], 1.0)
            self.assertEqual(
                metrics["violation_counts"], {"source_protection_failed": 1}
            )
            self.assertEqual(read_json(metrics_path), metrics)

    def test_review_required_has_deterministic_abstention_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "drafts.jsonl"
            predictions = root / "predictions.jsonl"
            atomic_write_jsonl(
                source,
                [
                    {
                        "id": "review",
                        "draft": "This draft needs a domain expert.",
                        "review_required": True,
                    }
                ],
            )
            fake_torch = types.SimpleNamespace(
                inference_mode=nullcontext,
                ones_like=lambda _value: _FakeTensor(),
            )
            tokenizer = _FakeTokenizer(["A confident but unsafe edit."])

            with (
                patch(
                    "mathwriting_rl.inference.load_model_config",
                    return_value=_model_config(),
                ),
                patch(
                    "mathwriting_rl.inference._load_editor",
                    return_value=(_FakeEditor(), tokenizer, fake_torch),
                ),
            ):
                edit_jsonl(
                    model_config_path=root / "model.json",
                    input_path=source,
                    output_path=predictions,
                    candidates=1,
                )

            prediction = list(read_jsonl(predictions))[0]
            self.assertNotIn(NEEDS_REVIEW, tokenizer.decoded)
            self.assertEqual(prediction["selected"], NEEDS_REVIEW)
            self.assertEqual(prediction["selected_masked"], NEEDS_REVIEW)
            self.assertEqual(prediction["selection_reason"], "abstention")
            self.assertTrue(
                any(
                    candidate["masked"] == NEEDS_REVIEW
                    for candidate in prediction["candidates"]
                )
            )


if __name__ == "__main__":
    unittest.main()
