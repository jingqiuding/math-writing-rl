from __future__ import annotations

import unittest

from mathwriting_rl.fidelity import FidelityConfig, validate_masked_edit
from mathwriting_rl.rewards import ConstrainedWritingReward, NEEDS_REVIEW


class HugeStyleScorer:
    def score(self, source: str, candidate: str, prompt: str | None = None) -> float:
        return 0.0 if candidate == source else 1000000.0


class ConstantOffsetScorer:
    def score(self, source: str, candidate: str, prompt: str | None = None) -> float:
        return 1000000.0


class RewardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reward = ConstrainedWritingReward(HugeStyleScorer())

    def test_fidelity_failure_cannot_be_compensated_by_style(self) -> None:
        value, details = self.reward.score_one(
            source="For all <<MATH_0000>>, the value is 2.",
            candidate="For some values, the value is 3.",
            expected_placeholders=["<<MATH_0000>>"],
            review_required=False,
        )
        self.assertEqual(value, -2.0)
        self.assertEqual(details["gate"], "fidelity_failed")

    def test_valid_rewards_are_bounded_and_copy_is_neutral(self) -> None:
        source = "We now prove <<MATH_0000>>."
        copy, _ = self.reward.score_one(
            source=source,
            candidate=source,
            expected_placeholders=["<<MATH_0000>>"],
            review_required=False,
        )
        valid, details = self.reward.score_one(
            source=source,
            candidate="We prove <<MATH_0000>> now.",
            expected_placeholders=["<<MATH_0000>>"],
            review_required=False,
        )
        self.assertEqual(copy, 0.0)
        self.assertEqual(valid, 1.0)
        self.assertTrue(details["fidelity_passed"])

    def test_abstention_contract(self) -> None:
        correct, _ = self.reward.score_one(
            source="Draft",
            candidate=NEEDS_REVIEW,
            expected_placeholders=[],
            review_required=True,
        )
        false, _ = self.reward.score_one(
            source="Draft",
            candidate=NEEDS_REVIEW,
            expected_placeholders=[],
            review_required=False,
        )
        unsafe, _ = self.reward.score_one(
            source="Draft",
            candidate="Edited",
            expected_placeholders=[],
            review_required=True,
        )
        self.assertEqual((correct, false, unsafe), (1.0, -0.25, -2.0))

    def test_number_and_logic_tripwires(self) -> None:
        result = validate_masked_edit(
            "For every input, the bound is at most 2.",
            "For some input, the bound is at least 3.",
            [],
            FidelityConfig(minimum_length_ratio=0.1),
        )
        self.assertFalse(result.passed)
        self.assertIn("number_tokens_changed", result.reasons)
        self.assertIn("logic_tokens_changed", result.reasons)

    def test_style_reward_uses_improvement_not_absolute_offset(self) -> None:
        reward = ConstrainedWritingReward(ConstantOffsetScorer())
        value, details = reward.score_one(
            source="We now establish the result.",
            candidate="We establish the result now.",
            expected_placeholders=[],
            review_required=False,
        )
        self.assertEqual(details["style_gain"], 0.0)
        self.assertLess(value, 0.0)

    def test_copy_does_not_bypass_source_placeholder_contract(self) -> None:
        value, details = self.reward.score_one(
            source="The formula placeholder is missing.",
            candidate="The formula placeholder is missing.",
            expected_placeholders=["<<MATH_0000>>"],
            review_required=False,
        )
        self.assertEqual(value, -2.0)
        self.assertIn(
            "source_placeholder_contract_invalid", details["fidelity_reasons"]
        )

    def test_token_reordering_and_malformed_placeholders_fail(self) -> None:
        reordered = validate_masked_edit(
            "First use 2 for all cases, then 3 for some cases.",
            "First use 3 for some cases, then 2 for all cases.",
            [],
            FidelityConfig(minimum_length_ratio=0.1),
        )
        self.assertIn("number_tokens_changed", reordered.reasons)
        self.assertIn("logic_tokens_changed", reordered.reasons)
        symbols = validate_masked_edit("Use α before β.", "Use β before α.", [])
        self.assertIn("math_symbols_changed", symbols.reasons)
        malformed = validate_masked_edit(
            "Use <<MATH_0000>>.",
            "Use <<MATH_10000>>.",
            ["<<MATH_0000>>"],
        )
        self.assertIn("malformed_reserved_placeholder", malformed.reasons)

    def test_prompt_batch_length_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "prompts"):
            self.reward(
                completions=["Draft"],
                source_masked=["Draft"],
                expected_placeholders=[[]],
                review_required=[False],
                prompts=[],
            )


if __name__ == "__main__":
    unittest.main()
