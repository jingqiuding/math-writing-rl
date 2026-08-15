from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .io import canonical_json_bytes, read_json


_DTYPES = {"float32", "float16", "bfloat16"}
_STAGES = {"sft", "dpo", "reward", "grpo"}
_RESERVED_CHAT_TEMPLATE_KWARGS = {
    "add_generation_prompt",
    "chat_template",
    "return_dict",
    "return_tensors",
    "tokenize",
    "tools",
}


def _strict_fields(data: Mapping[str, Any], cls: type[Any]) -> None:
    allowed = {item.name for item in dataclasses.fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {unknown}")


@dataclass(frozen=True)
class ModelConfig:
    schema_version: int
    name: str
    model_id: str
    revision: str
    family: str
    license: str
    dtype: str = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: str | None = None
    eos_token: str | None = None
    pad_token: str | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    supports_direct_generation: bool = True

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported model-config schema")
        if not self.model_id or not self.revision:
            raise ValueError("model_id and revision are required")
        if self.dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype {self.dtype}")
        if self.trust_remote_code:
            raise ValueError("trust_remote_code is intentionally unsupported")
        if not isinstance(self.chat_template_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        if not isinstance(self.supports_direct_generation, bool):
            raise ValueError("supports_direct_generation must be boolean")
        conflicts = sorted(
            _RESERVED_CHAT_TEMPLATE_KWARGS.intersection(self.chat_template_kwargs)
        )
        if conflicts:
            raise ValueError(f"reserved chat_template_kwargs: {conflicts}")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class TrainConfig:
    schema_version: int
    stage: str
    dataset_dir: str
    output_dir: str
    seed: int = 42
    require_cuda: bool = True
    initial_adapter_path: str | None = None
    resume_from_checkpoint: str | bool | None = None
    quantization: dict[str, Any] = field(default_factory=dict)
    lora: dict[str, Any] = field(default_factory=dict)
    trainer: dict[str, Any] = field(default_factory=dict)
    reward: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported training-config schema")
        if self.stage not in _STAGES:
            raise ValueError(f"unsupported training stage {self.stage}")
        if not self.dataset_dir or not self.output_dir:
            raise ValueError("dataset_dir and output_dir are required")
        for name in ("quantization", "lora", "trainer", "reward"):
            if not isinstance(getattr(self, name), dict):
                raise ValueError(f"{name} must be an object")
        enabled = bool(self.quantization.get("enabled", False))
        bits = self.quantization.get("bits", 4)
        if enabled and bits not in {4, 8}:
            raise ValueError("quantization bits must be 4 or 8")
        compute_dtype = self.quantization.get("compute_dtype", "bfloat16")
        if enabled and compute_dtype not in _DTYPES:
            raise ValueError(f"unsupported quantization compute dtype {compute_dtype}")
        if enabled and bits == 4 and self.quantization.get("quant_type", "nf4") not in {
            "nf4",
            "fp4",
        }:
            raise ValueError("4-bit quantization type must be nf4 or fp4")
        lora_enabled = bool(self.lora.get("enabled", True))
        if enabled and not lora_enabled and not self.initial_adapter_path:
            raise ValueError(
                "quantized training requires LoRA or an existing trainable adapter"
            )
        if lora_enabled and self.initial_adapter_path:
            raise ValueError(
                "set either lora.enabled or initial_adapter_path, not both"
            )
        if self.stage == "reward" and self.initial_adapter_path:
            raise ValueError("reward-model training cannot continue a causal-LM adapter")
        if self.stage == "grpo":
            generations = int(self.trainer.get("num_generations", 8))
            batch = int(self.trainer.get("per_device_train_batch_size", 1))
            processes = int(self.trainer.get("world_size_hint", 1))
            accumulation = int(self.trainer.get("gradient_accumulation_steps", 1))
            if min(generations, batch, processes, accumulation) <= 0:
                raise ValueError("GRPO batch and generation settings must be positive")
            if (batch * processes * accumulation) % generations:
                raise ValueError(
                    "GRPO effective batch must be divisible by num_generations"
                )
            if not self.reward.get("style_model") and not self.reward.get(
                "allow_heuristic_for_smoke_test", False
            ):
                raise ValueError("GRPO requires a style reward model")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_model_config(path: Path) -> ModelConfig:
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise ValueError("model config must be a JSON object")
    _strict_fields(data, ModelConfig)
    config = ModelConfig(**data)
    config.validate()
    return config


def load_train_config(path: Path) -> TrainConfig:
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise ValueError("training config must be a JSON object")
    _strict_fields(data, TrainConfig)
    config = TrainConfig(**data)
    config.validate()
    return config


def config_fingerprint(model: ModelConfig, train: TrainConfig) -> str:
    train_data = train.to_dict()
    # Checkpoint selection changes how an interrupted run is entered, not the
    # training semantics. Excluding it lets null -> true/path resume the run
    # whose manifest was written before the interruption.
    train_data["resume_from_checkpoint"] = None
    return hashlib.sha256(
        canonical_json_bytes({"model": model.to_dict(), "train": train_data})
    ).hexdigest()


def validate_model_stage(model: ModelConfig, stage: str) -> None:
    """Reject generation stages for checkpoints whose native template is incompatible."""

    if stage in {"grpo", "inference"} and not model.supports_direct_generation:
        raise ValueError(
            f"model preset {model.name!r} does not support direct {stage} generation; "
            "use SFT/DPO/reward training only or provide a separately verified "
            "non-reasoning template/extraction integration"
        )
