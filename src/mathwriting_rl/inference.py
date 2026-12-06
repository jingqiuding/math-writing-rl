from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from .config import ModelConfig, load_model_config, validate_model_stage
from .datasets import editor_prompt
from .io import atomic_write_jsonl, read_json, read_jsonl
from .model_loading import load_causal_editor
from .protection import ProtectionError, protect_latex, restore_latex
from .rewards import ConstrainedWritingReward, ConservativeHeuristicScorer, NEEDS_REVIEW
from .style_model import style_scorer_from_config


def _torch_dtype(torch: Any, name: str) -> Any:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _load_editor(
    model: ModelConfig,
    *,
    adapter_path: str | None,
    load_in_4bit: bool,
) -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("training dependencies are required for model inference") from exc
    tokenizer = AutoTokenizer.from_pretrained(
        model.model_id, revision=model.revision, trust_remote_code=False
    )
    if model.eos_token:
        tokenizer.eos_token = model.eos_token
    if model.pad_token:
        tokenizer.pad_token = model.pad_token
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs: dict[str, Any] = {
        "revision": model.revision,
        "trust_remote_code": False,
        "dtype": _torch_dtype(torch, model.dtype),
        "device_map": "auto",
    }
    if model.attn_implementation:
        kwargs["attn_implementation"] = model.attn_implementation
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=_torch_dtype(torch, model.dtype),
            bnb_4bit_use_double_quant=True,
        )
    editor = load_causal_editor(model, **kwargs)
    if adapter_path:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("peft is required to load an editor adapter") from exc
        editor = PeftModel.from_pretrained(editor, adapter_path)
    return editor.eval(), tokenizer, torch


def generate_candidates(
    editor: Any, tokenizer: Any, torch: Any, model_config: ModelConfig, prompt_text: str,
    *, maximum_new_tokens: int, candidates: int = 1, temperature: float = 0.7,
) -> list[str]:
    messages = [{"role": "user", "content": prompt_text}]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        **model_config.chat_template_kwargs,
    )
    if isinstance(encoded, Mapping):
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")
    else:
        input_ids = encoded
        attention_mask = torch.ones_like(input_ids)
    device = editor.get_input_embeddings().weight.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device) if attention_mask is not None else None
    generation_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": maximum_new_tokens,
        "do_sample": candidates > 1,
        "num_return_sequences": candidates,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if model_config.family == "qwen3_5":
        # The native chat checkpoint also ends generations at <|endoftext|>.
        stop_ids = editor.generation_config.eos_token_id
        if isinstance(stop_ids, list):
            generation_kwargs["eos_token_id"] = list(dict.fromkeys([tokenizer.eos_token_id, *stop_ids]))
    if candidates > 1:
        generation_kwargs["temperature"] = temperature
    with torch.inference_mode():
        generated = editor.generate(**generation_kwargs)
    prompt_length = input_ids.shape[-1]
    return tokenizer.batch_decode(
        generated[:, prompt_length:], skip_special_tokens=True
    )


def _reward_from_config(path: Path | None) -> ConstrainedWritingReward:
    if path is None:
        return ConstrainedWritingReward(ConservativeHeuristicScorer())
    config = read_json(path)
    style = config.get("style_model")
    if not isinstance(style, Mapping):
        raise ValueError("reward config requires style_model")
    scorer = style_scorer_from_config(style)
    return ConstrainedWritingReward(scorer)


def edit_jsonl(
    *,
    model_config_path: Path,
    input_path: Path,
    output_path: Path,
    adapter_path: str | None = None,
    reward_config_path: Path | None = None,
    candidates: int = 4,
    maximum_new_tokens: int = 512,
    temperature: float = 0.7,
    minimum_style_margin: float = 0.02,
    load_in_4bit: bool = False,
) -> dict[str, int]:
    if isinstance(candidates, bool) or not isinstance(candidates, int) or candidates <= 0:
        raise ValueError("candidates must be positive")
    if (
        isinstance(maximum_new_tokens, bool)
        or not isinstance(maximum_new_tokens, int)
        or maximum_new_tokens <= 0
    ):
        raise ValueError("maximum_new_tokens must be positive")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be positive")
    if (
        isinstance(minimum_style_margin, bool)
        or not isinstance(minimum_style_margin, (int, float))
        or not math.isfinite(minimum_style_margin)
        or not 0.0 <= minimum_style_margin <= 1.0
    ):
        raise ValueError("minimum_style_margin must be between 0 and 1")
    model_config = load_model_config(model_config_path)
    validate_model_stage(model_config, "inference")
    editor, tokenizer, torch = _load_editor(
        model_config, adapter_path=adapter_path, load_in_4bit=load_in_4bit
    )
    reward = _reward_from_config(reward_config_path)
    rows: list[dict[str, Any]] = []
    fallback_count = 0
    safety_abstention_count = 0
    for index, item in enumerate(read_jsonl(input_path)):
        identifier = str(item.get("id", index))
        draft = item.get("draft")
        if not isinstance(draft, str):
            raise ValueError(f"input {identifier} has no string draft")
        review_required = item.get("review_required", False)
        if not isinstance(review_required, bool):
            raise ValueError(f"input {identifier} review_required must be boolean")
        try:
            protected = protect_latex(draft)
        except ProtectionError as exc:
            safety_abstention_count += 1
            abstention_reward, _ = reward.score_one(
                source=draft,
                candidate=NEEDS_REVIEW,
                expected_placeholders=[],
                review_required=True,
            )
            failure_details = {
                "gate": "source_protection_failed",
                "fidelity_passed": False,
                "fidelity_reasons": ["source_protection_failed"],
            }
            rows.append(
                {
                    "id": identifier,
                    "draft": draft,
                    "source_masked": draft,
                    "expected_placeholders": [],
                    "selected_masked": NEEDS_REVIEW,
                    "selected": NEEDS_REVIEW,
                    "selected_reward": abstention_reward,
                    "selection_reason": "source_protection_failed",
                    "used_original_fallback": False,
                    "used_safety_abstention": True,
                    "candidates": [
                        {
                            "masked": NEEDS_REVIEW,
                            "reward": abstention_reward,
                            "details": failure_details,
                            "is_copy": False,
                        }
                    ],
                    "error": str(exc),
                }
            )
            continue
        prompt_text = editor_prompt(protected.masked, protected.mapping_text())
        decoded = generate_candidates(
            editor, tokenizer, torch, model_config, prompt_text,
            maximum_new_tokens=maximum_new_tokens, candidates=candidates, temperature=temperature,
        )
        scored: list[dict[str, Any]] = []
        copy_reward, copy_details = reward.score_one(
            source=protected.masked,
            candidate=protected.masked,
            expected_placeholders=protected.placeholders,
            review_required=review_required,
            prompt=prompt_text,
        )
        scored.append(
            {
                "masked": protected.masked,
                "reward": copy_reward,
                "details": copy_details,
                "is_copy": True,
            }
        )
        if review_required:
            abstention_reward, abstention_details = reward.score_one(
                source=protected.masked,
                candidate=NEEDS_REVIEW,
                expected_placeholders=protected.placeholders,
                review_required=True,
                prompt=prompt_text,
            )
            scored.append(
                {
                    "masked": NEEDS_REVIEW,
                    "reward": abstention_reward,
                    "details": abstention_details,
                    "is_copy": False,
                }
            )
        for candidate in decoded:
            candidate = candidate.strip()
            value, details = reward.score_one(
                source=protected.masked,
                candidate=candidate,
                expected_placeholders=protected.placeholders,
                review_required=review_required,
                prompt=prompt_text,
            )
            scored.append(
                {
                    "masked": candidate,
                    "reward": value,
                    "details": details,
                    "is_copy": candidate == protected.masked,
                }
            )
        best = max(scored, key=lambda value: float(value["reward"]))
        if float(best["reward"]) < minimum_style_margin and not review_required:
            best = scored[0]
        selected_masked = best["masked"]
        if selected_masked == NEEDS_REVIEW:
            selected = NEEDS_REVIEW
        else:
            try:
                selected = restore_latex(selected_masked, protected.spans)
            except ProtectionError:
                selected = draft
                best = scored[0]
        if best["is_copy"]:
            fallback_count += 1
        rows.append(
            {
                "id": identifier,
                "draft": draft,
                "source_masked": protected.masked,
                "expected_placeholders": list(protected.placeholders),
                "selected_masked": best["masked"],
                "selected": selected,
                "selected_reward": best["reward"],
                "selection_reason": best["details"].get("gate"),
                "used_original_fallback": bool(best["is_copy"]),
                "used_safety_abstention": False,
                "candidates": scored,
            }
        )
    atomic_write_jsonl(output_path, rows)
    return {
        "examples": len(rows),
        "original_fallbacks": fallback_count,
        "safety_abstentions": safety_abstention_count,
    }
