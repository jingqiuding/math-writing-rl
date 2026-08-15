from __future__ import annotations

import math
from typing import Any, Mapping


_DTYPES = {"float32", "float16", "bfloat16"}
_RESERVED_CHAT_TEMPLATE_KWARGS = {
    "add_generation_prompt",
    "max_length",
    "return_dict",
    "return_tensors",
    "tokenize",
    "truncation",
}


def _torch_dtype(torch: Any, name: str) -> Any:
    if name not in _DTYPES:
        raise ValueError(f"unsupported style-model dtype {name}")
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


class HuggingFaceStyleScorer:
    """Bounded scalar scorer for a trained sequence-classification reward model."""

    def __init__(
        self,
        model_id: str,
        *,
        revision: str = "main",
        adapter_path: str | None = None,
        device: str = "cuda",
        maximum_length: int = 2048,
        temperature: float = 1.0,
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        quant_type: str = "nf4",
        compute_dtype: str | None = None,
        double_quant: bool = True,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except ImportError as exc:
            raise RuntimeError("training dependencies are required for style scoring") from exc
        if temperature <= 0:
            raise ValueError("style-score temperature must be positive")
        if maximum_length <= 0:
            raise ValueError("style-score maximum_length must be positive")
        if quant_type not in {"nf4", "fp4"}:
            raise ValueError("style-model 4-bit quantization type must be nf4 or fp4")
        chat_kwargs = dict(chat_template_kwargs or {})
        conflicts = sorted(_RESERVED_CHAT_TEMPLATE_KWARGS.intersection(chat_kwargs))
        if conflicts:
            raise ValueError(
                f"reserved style-model chat_template_kwargs: {conflicts}"
            )
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=False
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._device = torch.device(device)
        model_dtype = _torch_dtype(torch, dtype)
        model_kwargs: dict[str, Any] = {
            "revision": revision,
            "num_labels": 1,
            "trust_remote_code": False,
            "dtype": model_dtype,
        }
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=quant_type,
                bnb_4bit_compute_dtype=_torch_dtype(
                    torch, compute_dtype or dtype
                ),
                bnb_4bit_use_double_quant=double_quant,
            )
            # Quantized models cannot be moved with `.to()` after loading.
            model_kwargs["device_map"] = {"": str(self._device)}
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, **model_kwargs
        )
        model.config.pad_token_id = self._tokenizer.pad_token_id
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("peft is required to load a reward adapter") from exc
            model = PeftModel.from_pretrained(model, adapter_path)
        self._model = model.eval() if load_in_4bit else model.to(self._device).eval()
        self._maximum_length = maximum_length
        self._temperature = temperature
        self._chat_template_kwargs = chat_kwargs

    def score(self, source: str, candidate: str, prompt: str | None = None) -> float:
        # RewardTrainer tokenizes an explicit conversational preference by
        # applying the chat template to `prompt + chosen/rejected`. Reproduce
        # that exact role structure here instead of flattening it as plain text.
        messages = [
            {
                "role": "user",
                "content": prompt if prompt is not None else f"Draft:\n{source}",
            },
            {"role": "assistant", "content": candidate},
        ]
        encoded = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt",
            return_dict=True,
            truncation=True,
            max_length=self._maximum_length,
            **self._chat_template_kwargs,
        )
        if not isinstance(encoded, Mapping):
            encoded = {
                "input_ids": encoded,
                "attention_mask": self._torch.ones_like(encoded),
            }
        encoded = {key: value.to(self._device) for key, value in encoded.items()}
        with self._torch.inference_mode():
            logit = float(self._model(**encoded).logits.reshape(-1)[0].item())
        if not math.isfinite(logit):
            raise ValueError("style reward model produced a nonfinite logit")
        return math.tanh(logit / self._temperature)


def style_scorer_from_config(settings: Mapping[str, Any]) -> HuggingFaceStyleScorer:
    """Build a scorer from the shared training/inference style-model schema."""

    model_id = settings.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("reward.style_model requires model_id")
    adapter_path = settings.get("adapter_path")
    if adapter_path is not None and not isinstance(adapter_path, str):
        raise ValueError("reward.style_model adapter_path must be a string or null")
    chat_template_kwargs = settings.get("chat_template_kwargs", {})
    if not isinstance(chat_template_kwargs, Mapping):
        raise ValueError("reward.style_model chat_template_kwargs must be an object")
    compute_dtype = settings.get("compute_dtype")
    return HuggingFaceStyleScorer(
        model_id,
        revision=str(settings.get("revision", "main")),
        adapter_path=adapter_path,
        device=str(settings.get("device", "cuda")),
        maximum_length=int(settings.get("maximum_length", 2048)),
        temperature=float(settings.get("temperature", 1.0)),
        dtype=str(settings.get("dtype", "bfloat16")),
        load_in_4bit=bool(settings.get("load_in_4bit", False)),
        quant_type=str(settings.get("quant_type", "nf4")),
        compute_dtype=None if compute_dtype is None else str(compute_dtype),
        double_quant=bool(settings.get("double_quant", True)),
        chat_template_kwargs=dict(chat_template_kwargs),
    )
