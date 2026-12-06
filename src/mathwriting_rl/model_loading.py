from __future__ import annotations

from typing import Any, Mapping

from .config import ModelConfig, TrainConfig


def load_causal_editor(model: ModelConfig, **kwargs: Any) -> Any:
    """Load a text editor, including the decoder from a multimodal Qwen checkpoint."""
    if model.family == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM

        # This class reads the nested text_config and maps model.language_model.*
        # to model.*. Check that every decoder tensor was actually restored.
        editor, load_info = Qwen3_5ForCausalLM.from_pretrained(
            model.model_id, output_loading_info=True, **kwargs
        )
        incomplete = [
            key for field in ("missing_keys", "mismatched_keys")
            for key in load_info.get(field, ())
        ]
        if incomplete:
            raise ValueError(f"Qwen text checkpoint has uninitialized tensors: {incomplete[:5]}")
        return editor

    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model.model_id, **kwargs)


def continue_trainable_adapter(
    imports: Mapping[str, Any],
    model: ModelConfig,
    train: TrainConfig,
    quantization: Any,
) -> Any | None:
    """Load one existing causal-LM adapter as trainable without adding another adapter."""

    if not train.initial_adapter_path:
        return None
    if train.stage == "reward":
        raise ValueError("reward-model training cannot continue a causal-LM adapter")
    try:
        from peft import PeftModel, prepare_model_for_kbit_training
    except ImportError as exc:
        raise RuntimeError("transformers and peft are required to continue an adapter") from exc
    torch = imports["torch"]
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[model.dtype]
    kwargs: dict[str, Any] = {
        "revision": model.revision,
        "trust_remote_code": False,
        "dtype": dtype,
    }
    if quantization is not None:
        kwargs["quantization_config"] = quantization
    if model.attn_implementation:
        kwargs["attn_implementation"] = model.attn_implementation
    base = load_causal_editor(model, **kwargs)
    if quantization is not None:
        base = prepare_model_for_kbit_training(
            base,
            use_gradient_checkpointing=bool(
                train.trainer.get("gradient_checkpointing", True)
            ),
        )
    # TRL 1.10 detects a pretrained `default` adapter and snapshots it as a
    # frozen `ref` adapter for DPO and nonzero-beta GRPO before optimization.
    return PeftModel.from_pretrained(
        base,
        train.initial_adapter_path,
        adapter_name="default",
        is_trainable=True,
    )
