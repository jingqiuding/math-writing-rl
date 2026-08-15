from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Protocol, Sequence

from .fidelity import FidelityConfig, validate_masked_edit


NEEDS_REVIEW = "NEEDS_REVIEW"


class StyleScorer(Protocol):
    def score(self, source: str, candidate: str, prompt: str | None = None) -> float: ...


class ConservativeHeuristicScorer:
    """A bounded smoke-test scorer, not a substitute for a learned or human style judge."""

    _SPACE = re.compile(r"[ \t]{2,}")
    _REPETITION = re.compile(r"\b(\w{3,})\s+\1\b", re.IGNORECASE)

    def score(self, source: str, candidate: str, prompt: str | None = None) -> float:
        if candidate == source:
            return 0.0
        penalty = 0.0
        penalty += 0.08 * len(self._SPACE.findall(candidate))
        penalty += 0.12 * len(self._REPETITION.findall(candidate))
        source_sentences = max(1, source.count(".") + source.count(";") + source.count(":"))
        candidate_sentences = max(
            1, candidate.count(".") + candidate.count(";") + candidate.count(":")
        )
        source_density = len(source) / source_sentences
        candidate_density = len(candidate) / candidate_sentences
        density_gain = max(-1.0, min(1.0, (source_density - candidate_density) / 120.0))
        return max(-0.25, min(0.25, 0.15 * density_gain - penalty))


@dataclass(frozen=True)
class RewardConfig:
    invalid_reward: float = -2.0
    correct_review_reward: float = 1.0
    false_review_reward: float = -0.25
    edit_distance_penalty: float = 0.03
    valid_minimum: float = -1.0
    valid_maximum: float = 1.0

    def validate(self) -> None:
        values = (
            self.invalid_reward,
            self.correct_review_reward,
            self.false_review_reward,
            self.edit_distance_penalty,
            self.valid_minimum,
            self.valid_maximum,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("reward configuration values must be finite")
        if self.invalid_reward >= self.valid_minimum:
            raise ValueError("invalid_reward must be below every valid-edit reward")
        if self.valid_minimum >= self.valid_maximum:
            raise ValueError("valid reward bounds are invalid")
        if self.edit_distance_penalty < 0:
            raise ValueError("edit_distance_penalty must be nonnegative")
        if not self.valid_minimum <= self.correct_review_reward <= self.valid_maximum:
            raise ValueError("correct_review_reward must lie within valid reward bounds")


def normalized_edit_distance(source: str, candidate: str) -> float:
    return 1.0 - SequenceMatcher(None, source, candidate, autojunk=False).ratio()


def _completion_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(value).strip()


class ConstrainedWritingReward:
    def __init__(
        self,
        style_scorer: StyleScorer | None = None,
        *,
        reward_config: RewardConfig | None = None,
        fidelity_config: FidelityConfig | None = None,
    ) -> None:
        self.style_scorer = style_scorer or ConservativeHeuristicScorer()
        self.reward_config = reward_config or RewardConfig()
        self.reward_config.validate()
        self.fidelity_config = fidelity_config or FidelityConfig()

    def score_one(
        self,
        *,
        source: str,
        candidate: str,
        expected_placeholders: Sequence[str],
        review_required: bool,
        prompt: str | None = None,
    ) -> tuple[float, dict[str, Any]]:
        cfg = self.reward_config
        candidate = candidate.strip()
        if candidate == NEEDS_REVIEW:
            reward = (
                cfg.correct_review_reward if review_required else cfg.false_review_reward
            )
            return reward, {"gate": "abstention", "fidelity_passed": None}
        if review_required:
            return cfg.invalid_reward, {
                "gate": "review_required_but_edited",
                "fidelity_passed": None,
            }

        fidelity = validate_masked_edit(
            source, candidate, expected_placeholders, self.fidelity_config
        )
        if not fidelity.passed:
            return cfg.invalid_reward, {
                "gate": "fidelity_failed",
                "fidelity_passed": False,
                "fidelity_reasons": list(fidelity.reasons),
            }
        if candidate == source.strip():
            return 0.0, {
                "gate": "copy",
                "fidelity_passed": True,
                "style_source": None,
                "style_candidate": None,
                "style_gain": 0.0,
            }

        style_source = float(self.style_scorer.score(source, source, prompt))
        style_candidate = float(self.style_scorer.score(source, candidate, prompt))
        if not math.isfinite(style_source) or not math.isfinite(style_candidate):
            return cfg.invalid_reward, {
                "gate": "nonfinite_style_score",
                "fidelity_passed": True,
            }
        style_gain = style_candidate - style_source
        distance = normalized_edit_distance(source, candidate)
        utility = style_gain - cfg.edit_distance_penalty * distance
        reward = max(cfg.valid_minimum, min(cfg.valid_maximum, utility))
        return reward, {
            "gate": "valid_edit",
            "fidelity_passed": True,
            "style_source": style_source,
            "style_candidate": style_candidate,
            "style_gain": style_gain,
            "edit_distance": distance,
            "reward": reward,
        }

    def __call__(
        self,
        completions: Sequence[Any],
        source_masked: Sequence[str],
        expected_placeholders: Sequence[Sequence[str]],
        review_required: Sequence[bool],
        prompts: Sequence[Any] | None = None,
        **_: Any,
    ) -> list[float]:
        if not (
            len(completions)
            == len(source_masked)
            == len(expected_placeholders)
            == len(review_required)
        ):
            raise ValueError("reward inputs have inconsistent batch lengths")
        if prompts is not None and len(prompts) != len(completions):
            raise ValueError("prompts have inconsistent batch length")
        rewards: list[float] = []
        for index, completion in enumerate(completions):
            prompt = None if prompts is None else _completion_text(prompts[index])
            value, _details = self.score_one(
                source=source_masked[index],
                candidate=_completion_text(completion),
                expected_placeholders=expected_placeholders[index],
                review_required=bool(review_required[index]),
                prompt=prompt,
            )
            rewards.append(value)
        return rewards
