from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .protection import (
    PLACEHOLDER_RE,
    RESERVED_PLACEHOLDER_PREFIX_RE,
    ProtectionError,
    scan_locked_spans,
)


_NUMBER_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?!\w|\.\d)"
)
_LOGIC_RE = re.compile(
    r"\b(?:if and only if|only if|at most|at least|less than|greater than|"
    r"all|every|each|any|some|exists|unique|no|not|never|without|unless|"
    r"necessary|sufficient|implies|iff|positive|negative|nonnegative|nonpositive)\b",
    re.IGNORECASE,
)
_MATH_SYMBOL_RE = re.compile(r"[∀∃∈∉∑∏∫≤≥≠≈∞√α-ωΑ-Ω]")
_RAW_TEX_COMMAND_RE = re.compile(r"(?<!\\)\\[A-Za-z@]+\*?")
_FORBIDDEN_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]")


@dataclass(frozen=True)
class FidelityConfig:
    require_placeholder_order: bool = True
    preserve_numbers: bool = True
    preserve_logic_tokens: bool = True
    preserve_math_symbols: bool = True
    preserve_raw_tex_commands: bool = True
    reject_new_latex: bool = True
    reject_control_characters: bool = True
    minimum_length_ratio: float = 0.55
    maximum_length_ratio: float = 1.80

    def validate(self) -> None:
        if not math.isfinite(self.minimum_length_ratio) or not math.isfinite(
            self.maximum_length_ratio
        ):
            raise ValueError("length-ratio bounds must be finite")
        if not 0.0 <= self.minimum_length_ratio <= 1.0:
            raise ValueError("minimum_length_ratio must be between zero and one")
        if self.maximum_length_ratio < 1.0:
            raise ValueError("maximum_length_ratio must be at least one")


@dataclass(frozen=True)
class FidelityResult:
    passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {"passed": self.passed, "reasons": list(self.reasons)}


def _tokens(pattern: re.Pattern[str], text: str) -> list[str]:
    return [match.group(0).casefold() for match in pattern.finditer(text)]


def _placeholder_contract(text: str) -> tuple[list[str], bool]:
    tokens = [match.group(0) for match in PLACEHOLDER_RE.finditer(text)]
    residual = PLACEHOLDER_RE.sub("", text)
    return tokens, RESERVED_PLACEHOLDER_PREFIX_RE.search(residual) is not None


def validate_masked_edit(
    source: str,
    candidate: str,
    expected_placeholders: Sequence[str],
    config: FidelityConfig | None = None,
) -> FidelityResult:
    settings = config or FidelityConfig()
    settings.validate()
    reasons: list[str] = []
    expected = list(expected_placeholders)
    source_actual, source_malformed = _placeholder_contract(source)
    actual, candidate_malformed = _placeholder_contract(candidate)
    expected_strings = all(isinstance(value, str) for value in expected)
    if (
        not expected_strings
        or len(expected) != len(set(expected))
        or any(PLACEHOLDER_RE.fullmatch(value) is None for value in expected)
    ):
        reasons.append("invalid_expected_placeholder_contract")
    if source_malformed or source_actual != expected:
        reasons.append("source_placeholder_contract_invalid")
    if candidate_malformed:
        reasons.append("malformed_reserved_placeholder")
    expected_set = set(expected) if expected_strings else set()
    unknown = sorted(set(actual) - expected_set)
    missing = sorted(expected_set - set(actual))
    duplicates = sorted(value for value in set(actual) if actual.count(value) != 1)
    if unknown:
        reasons.append("unknown_placeholders:" + ",".join(unknown))
    if missing:
        reasons.append("missing_placeholders:" + ",".join(missing))
    if duplicates:
        reasons.append("duplicate_placeholders:" + ",".join(duplicates))
    if settings.require_placeholder_order and actual != expected:
        reasons.append("placeholder_order_changed")

    if settings.reject_new_latex:
        try:
            if scan_locked_spans(candidate):
                reasons.append("new_or_raw_latex_span")
        except ProtectionError:
            reasons.append("malformed_latex_span")

    if settings.preserve_numbers and _tokens(_NUMBER_RE, source) != _tokens(
        _NUMBER_RE, candidate
    ):
        reasons.append("number_tokens_changed")
    if settings.preserve_logic_tokens and _tokens(_LOGIC_RE, source) != _tokens(
        _LOGIC_RE, candidate
    ):
        reasons.append("logic_tokens_changed")
    if settings.preserve_math_symbols and _tokens(_MATH_SYMBOL_RE, source) != _tokens(
        _MATH_SYMBOL_RE, candidate
    ):
        reasons.append("math_symbols_changed")
    if settings.preserve_raw_tex_commands and _tokens(
        _RAW_TEX_COMMAND_RE, source
    ) != _tokens(_RAW_TEX_COMMAND_RE, candidate):
        reasons.append("raw_tex_commands_changed")
    if settings.reject_control_characters and _FORBIDDEN_CONTROL_RE.search(candidate):
        reasons.append("forbidden_control_character")
    if settings.reject_control_characters and _FORBIDDEN_CONTROL_RE.search(source):
        reasons.append("source_forbidden_control_character")

    source_length = max(1, len(source.strip()))
    ratio = len(candidate.strip()) / source_length
    if ratio < settings.minimum_length_ratio:
        reasons.append("candidate_too_short")
    if ratio > settings.maximum_length_ratio:
        reasons.append("candidate_too_long")
    return FidelityResult(not reasons, tuple(reasons))
