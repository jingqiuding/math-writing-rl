from __future__ import annotations

import hashlib
import importlib.metadata
import platform
from pathlib import Path
from typing import Any, Mapping

from .config import (
    ModelConfig,
    TrainConfig,
    config_fingerprint,
    load_model_config,
    load_train_config,
    validate_model_stage,
)
from .fidelity import FidelityConfig
from .io import (
    atomic_write_json,
    canonical_json_bytes,
    read_json,
    read_jsonl,
    sha256_file,
)
from .model_loading import continue_trainable_adapter, load_causal_editor
from .rewards import ConstrainedWritingReward, RewardConfig
from .style_model import HuggingFaceStyleScorer, style_scorer_from_config


_REQUIRED_COLUMNS = {
    "sft": {"prompt", "completion"},
    "dpo": {"prompt", "chosen", "rejected"},
    "reward": {"prompt", "chosen", "rejected"},
    "grpo": {"prompt", "source_masked", "expected_placeholders", "review_required"},
}


def _training_imports() -> dict[str, Any]:
    try:
        import torch
        from accelerate import PartialState
        from datasets import load_dataset
        from peft import LoraConfig, TaskType
        from transformers import AutoTokenizer, BitsAndBytesConfig, set_seed
        from trl import (
            DPOConfig,
            DPOTrainer,
            GRPOConfig,
            GRPOTrainer,
            RewardConfig as TRLRewardConfig,
            RewardTrainer,
            SFTConfig,
            SFTTrainer,
        )
    except ImportError as exc:
        raise RuntimeError(
            "training dependencies are missing; install the 'train' extra and a "
            "CUDA-compatible PyTorch build"
        ) from exc
    return locals()


def _dtype(torch: Any, name: str) -> Any:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _validate_dataset(path: Path, stage: str, *, allow_empty: bool = False) -> int:
    count = 0
    for row in read_jsonl(path):
        missing = _REQUIRED_COLUMNS[stage] - set(row)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        count += 1
    if count == 0 and not allow_empty:
        raise ValueError(f"{path} is empty")
    return count


def _verified_dataset_inputs(
    config: TrainConfig,
) -> tuple[Path, Path, int, int, Mapping[str, Any]]:
    root = Path(config.dataset_dir)
    manifest = read_json(root / "manifest.json")
    if not isinstance(manifest, Mapping) or manifest.get("schema_version") != 1:
        raise ValueError("processed dataset has an unsupported manifest schema")
    stored_fingerprint = manifest.get("dataset_fingerprint")
    if not isinstance(stored_fingerprint, str):
        raise ValueError("processed dataset manifest has no dataset_fingerprint")
    fingerprint_payload = dict(manifest)
    fingerprint_payload.pop("dataset_fingerprint", None)
    actual_fingerprint = hashlib.sha256(
        canonical_json_bytes(fingerprint_payload)
    ).hexdigest()
    if actual_fingerprint != stored_fingerprint:
        raise ValueError("processed dataset manifest fingerprint mismatch")

    dataset_name = "preference" if config.stage == "dpo" else config.stage
    shards = manifest.get("shards")
    counts = manifest.get("counts")
    if not isinstance(shards, Mapping) or not isinstance(counts, Mapping):
        raise ValueError("processed dataset manifest has no shard metadata")
    dataset_shards = shards.get(dataset_name)
    dataset_counts = counts.get(dataset_name)
    if not isinstance(dataset_shards, Mapping) or not isinstance(
        dataset_counts, Mapping
    ):
        raise ValueError(f"processed dataset manifest has no {dataset_name} shards")

    verified: dict[str, tuple[Path, int]] = {}
    for split in ("train", "validation"):
        record = dataset_shards.get(split)
        if not isinstance(record, Mapping):
            raise ValueError(f"processed dataset manifest has no {dataset_name}/{split} shard")
        expected_relative = (Path(dataset_name) / f"{split}.jsonl").as_posix()
        if record.get("path") != expected_relative:
            raise ValueError(
                f"processed dataset manifest has unexpected {dataset_name}/{split} path"
            )
        path = root / expected_relative
        expected_hash = record.get("sha256")
        if not isinstance(expected_hash, str) or sha256_file(path) != expected_hash:
            raise ValueError(f"processed dataset {dataset_name}/{split} hash mismatch")
        count = _validate_dataset(
            path, config.stage, allow_empty=split == "validation"
        )
        if record.get("rows") != count or dataset_counts.get(split) != count:
            raise ValueError(f"processed dataset {dataset_name}/{split} row-count mismatch")
        verified[split] = (path, count)
    return (
        verified["train"][0],
        verified["validation"][0],
        verified["train"][1],
        verified["validation"][1],
        manifest,
    )


def _attach_chat_template_kwargs(dataset: Any, kwargs: Mapping[str, Any]) -> Any:
    if not kwargs:
        return dataset
    return dataset.map(
        lambda _example: {"chat_template_kwargs": dict(kwargs)},
        desc="Attaching model chat-template arguments",
    )


def _normalize_empty_evaluation(
    trainer_kwargs: dict[str, Any], *, has_eval_dataset: bool
) -> None:
    if has_eval_dataset:
        return
    if trainer_kwargs.get("load_best_model_at_end", False):
        raise ValueError("load_best_model_at_end requires a non-empty validation shard")
    trainer_kwargs["eval_strategy"] = "no"
    trainer_kwargs["do_eval"] = False
    trainer_kwargs["eval_on_start"] = False
    trainer_kwargs.pop("eval_steps", None)


def _prepare_output(
    output: Path, model: ModelConfig, train: TrainConfig, dataset_manifest: Mapping[str, Any]
) -> None:
    fingerprint = config_fingerprint(model, train)
    manifest_path = output / "run_manifest.json"
    if output.exists() and any(output.iterdir()):
        if not train.resume_from_checkpoint:
            raise FileExistsError(f"refusing to overwrite non-empty {output}")
        if not manifest_path.exists():
            raise ValueError("resume output has no run manifest")
        previous = read_json(manifest_path)
        if previous.get("config_fingerprint") != fingerprint:
            raise ValueError("resume configuration fingerprint differs")
        if previous.get("dataset_fingerprint") != dataset_manifest.get(
            "dataset_fingerprint"
        ):
            raise ValueError("resume dataset fingerprint differs")
        return
    output.mkdir(parents=True, exist_ok=True)
    packages: dict[str, str] = {}
    for package in ("torch", "transformers", "trl", "peft", "datasets", "accelerate"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "missing"
    atomic_write_json(
        manifest_path,
        {
            "schema_version": 1,
            "status": "training",
            "config_fingerprint": fingerprint,
            "dataset_fingerprint": dataset_manifest.get("dataset_fingerprint"),
            "model": model.to_dict(),
            "train": train.to_dict(),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "packages": packages,
            },
        },
    )


def _quantization(imports: Mapping[str, Any], train: TrainConfig, model: ModelConfig) -> Any:
    settings = train.quantization
    if not settings.get("enabled", False):
        return None
    torch = imports["torch"]
    BitsAndBytesConfig = imports["BitsAndBytesConfig"]
    bits = int(settings.get("bits", 4))
    if bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=settings.get("quant_type", "nf4"),
        bnb_4bit_compute_dtype=_dtype(torch, settings.get("compute_dtype", model.dtype)),
        bnb_4bit_use_double_quant=bool(settings.get("double_quant", True)),
    )


def _lora(imports: Mapping[str, Any], train: TrainConfig) -> Any:
    settings = train.lora
    if not settings.get("enabled", True):
        return None
    LoraConfig = imports["LoraConfig"]
    TaskType = imports["TaskType"]
    reward_stage = train.stage == "reward"
    modules_to_save = settings.get("modules_to_save")
    if reward_stage and modules_to_save is None:
        modules_to_save = ["score"]
    return LoraConfig(
        r=int(settings.get("r", 32)),
        lora_alpha=int(settings.get("alpha", 64)),
        lora_dropout=float(settings.get("dropout", 0.05)),
        bias=settings.get("bias", "none"),
        target_modules=settings.get("target_modules", "all-linear"),
        task_type=TaskType.SEQ_CLS if reward_stage else TaskType.CAUSAL_LM,
        modules_to_save=modules_to_save,
    )


def _style_scorer(settings: Mapping[str, Any]) -> HuggingFaceStyleScorer | None:
    model = settings.get("style_model")
    if not model:
        return None
    if not isinstance(model, Mapping):
        raise ValueError("reward.style_model must be an object")
    return style_scorer_from_config(model)


def run_training(model_path: Path, train_path: Path) -> dict[str, Any]:
    model = load_model_config(model_path)
    train = load_train_config(train_path)
    validate_model_stage(model, train.stage)
    imports = _training_imports()
    torch = imports["torch"]
    distributed = imports["PartialState"]()
    if train.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this training config")
    imports["set_seed"](train.seed)

    train_file, eval_file, train_count, eval_count, dataset_manifest = (
        _verified_dataset_inputs(train)
    )
    output = Path(train.output_dir).resolve()
    if distributed.is_main_process:
        _prepare_output(output, model, train, dataset_manifest)
    distributed.wait_for_everyone()

    load_dataset = imports["load_dataset"]
    train_dataset = load_dataset("json", data_files=str(train_file), split="train")
    eval_dataset = (
        load_dataset("json", data_files=str(eval_file), split="train")
        if eval_count
        else None
    )
    # TRL 1.10 reads chat-template kwargs from each example for offline
    # SFT/DPO/reward preprocessing. GRPO instead exposes a config-level field.
    if train.stage in {"sft", "dpo", "reward"} and model.chat_template_kwargs:
        with distributed.main_process_first():
            train_dataset = _attach_chat_template_kwargs(
                train_dataset, model.chat_template_kwargs
            )
            if eval_dataset is not None:
                eval_dataset = _attach_chat_template_kwargs(
                    eval_dataset, model.chat_template_kwargs
                )
    tokenizer = imports["AutoTokenizer"].from_pretrained(
        model.model_id,
        revision=model.revision,
        trust_remote_code=False,
    )
    if model.eos_token:
        tokenizer.eos_token = model.eos_token
    if model.pad_token:
        tokenizer.pad_token = model.pad_token
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" if train.stage in {"dpo", "grpo"} else "right"

    trainer_kwargs = dict(train.trainer)
    trainer_kwargs.pop("world_size_hint", None)
    trainer_kwargs.setdefault("seed", train.seed)
    trainer_kwargs.setdefault("output_dir", str(output / "checkpoints"))
    _normalize_empty_evaluation(
        trainer_kwargs, has_eval_dataset=eval_dataset is not None
    )
    if train.stage == "grpo" and model.chat_template_kwargs:
        trainer_kwargs.setdefault(
            "chat_template_kwargs", dict(model.chat_template_kwargs)
        )
    model_init_kwargs: dict[str, Any] = {
        "revision": model.revision,
        "trust_remote_code": False,
        "dtype": _dtype(torch, model.dtype),
    }
    if model.attn_implementation:
        model_init_kwargs["attn_implementation"] = model.attn_implementation
    trainer_kwargs.setdefault("model_init_kwargs", model_init_kwargs)
    quantization = _quantization(imports, train, model)
    continued_model = continue_trainable_adapter(imports, model, train, quantization)
    train_model = continued_model
    if train_model is None and train.stage == "sft" and model.family == "qwen3_5":
        # TRL infers the vision-language architecture from the Hub model ID.
        # Load the text decoder explicitly for the manuscript SFT dataset.
        kwargs = dict(trainer_kwargs["model_init_kwargs"])
        if quantization is not None:
            kwargs["quantization_config"] = quantization
        train_model = load_causal_editor(model, **kwargs)
    if train_model is not None:
        trainer_kwargs.pop("model_init_kwargs", None)
    lora = None if continued_model is not None else _lora(imports, train)
    common = {
        "model": train_model if train_model is not None else model.model_id,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "processing_class": tokenizer,
        "quantization_config": None if train_model is not None else quantization,
        "peft_config": lora,
    }

    if train.stage == "sft":
        if model.eos_token:
            trainer_kwargs.setdefault("eos_token", model.eos_token)
        args = imports["SFTConfig"](**trainer_kwargs)
        trainer = imports["SFTTrainer"](args=args, **common)
    elif train.stage == "dpo":
        args = imports["DPOConfig"](**trainer_kwargs)
        trainer = imports["DPOTrainer"](ref_model=None, args=args, **common)
    elif train.stage == "reward":
        args = imports["TRLRewardConfig"](**trainer_kwargs)
        trainer = imports["RewardTrainer"](args=args, **common)
    else:
        scorer = _style_scorer(train.reward)
        reward_function = ConstrainedWritingReward(
            style_scorer=scorer,
            reward_config=RewardConfig(
                invalid_reward=float(train.reward.get("invalid_reward", -2.0)),
                edit_distance_penalty=float(
                    train.reward.get("edit_distance_penalty", 0.03)
                ),
            ),
            fidelity_config=FidelityConfig(
                preserve_numbers=bool(train.reward.get("preserve_numbers", True)),
                preserve_logic_tokens=bool(
                    train.reward.get("preserve_logic_tokens", True)
                ),
            ),
        )
        args = imports["GRPOConfig"](**trainer_kwargs)
        trainer = imports["GRPOTrainer"](
            reward_funcs=[reward_function], args=args, **common
        )

    result = trainer.train(resume_from_checkpoint=train.resume_from_checkpoint)
    trainer.save_model(str(output / "adapter"))
    trainer.save_state()
    metrics = dict(result.metrics)
    metrics.update({"train_examples": train_count, "eval_examples": eval_count})
    distributed.wait_for_everyone()
    if distributed.is_main_process:
        tokenizer.save_pretrained(str(output / "adapter"))
        atomic_write_json(output / "train_metrics.json", metrics)
        manifest = read_json(output / "run_manifest.json")
        manifest["status"] = "complete"
        manifest["metrics"] = metrics
        atomic_write_json(output / "run_manifest.json", manifest)
        (output / "_SUCCESS").write_text("complete\n", encoding="utf-8")
    distributed.wait_for_everyone()
    return metrics
