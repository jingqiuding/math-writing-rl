from __future__ import annotations

import unittest
from dataclasses import replace

from mathwriting_rl.protection import (
    ProtectionError,
    mask_target_from_source,
    protect_latex,
    restore_latex,
    scan_locked_spans,
)


class ProtectionTests(unittest.TestCase):
    def test_round_trip_mixed_latex(self) -> None:
        source = (
            r"For $x\in\mathbb R$, Eq. \eqref{eq:one} and \citep[Sec. 2]{smith} imply "
            "the claim.\n"
            r"\begin{align}x+y&=1\\x-y&=0\end{align}"
        )
        protected = protect_latex(source)
        self.assertEqual(
            [span.kind for span in protected.spans],
            ["MATH", "REF", "CITE", "MATH"],
        )
        self.assertEqual(restore_latex(protected.masked, protected.spans), source)

    def test_escaped_dollar_and_comment_are_not_math(self) -> None:
        source = "The cost is \\$5. % ignore $comment$\nThe variable is $x$."
        protected = protect_latex(source)
        self.assertEqual(len(protected.spans), 1)
        self.assertEqual(protected.spans[0].raw, "$x$")

    def test_unclosed_inline_math_fails_closed(self) -> None:
        with self.assertRaises(ProtectionError):
            protect_latex("Suppose $x is positive.")

    def test_unclosed_math_environment_fails_closed(self) -> None:
        with self.assertRaises(ProtectionError):
            protect_latex(r"Before \begin{equation}x=1")

    def test_standard_matrix_and_eqnarray_environments_are_locked(self) -> None:
        source = protect_latex(
            r"Use \begin{pmatrix}a&b\\c&d\end{pmatrix} and "
            r"\begin{eqnarray}x&=&1\end{eqnarray}."
        )
        self.assertEqual([span.kind for span in source.spans], ["MATH", "MATH"])

    def test_target_requires_exact_locked_bytes(self) -> None:
        source = protect_latex(r"Therefore $x^2\leq 1$ by \ref{eq:a}.")
        target = r"Thus, $x^2\leq 1$ follows from \ref{eq:a}."
        masked = mask_target_from_source(source, target)
        self.assertEqual(restore_latex(masked, source.spans), target)
        with self.assertRaises(ProtectionError):
            mask_target_from_source(
                source, r"Thus, $x^2<1$ follows from \ref{eq:a}."
            )

    def test_restoration_rejects_missing_duplicate_and_reordered(self) -> None:
        source = protect_latex(r"Use $x$ and $y$.")
        first, second = source.placeholders
        with self.assertRaises(ProtectionError):
            restore_latex(f"Use {first}.", source.spans)
        with self.assertRaises(ProtectionError):
            restore_latex(f"Use {first}, {first}, and {second}.", source.spans)
        with self.assertRaises(ProtectionError):
            restore_latex(f"Use {second} and {first}.", source.spans)

    def test_placeholder_collision_is_rejected(self) -> None:
        with self.assertRaises(ProtectionError):
            protect_latex("Already <<MATH_0000>> present")
        with self.assertRaises(ProtectionError):
            protect_latex("Malformed <<MATH_10000>> is still reserved")

    def test_malformed_locked_commands_fail_closed(self) -> None:
        for source in (
            r"An unclosed citation \cite[Sec. 2{smith}.",
            r"A missing reference argument \ref follows.",
            r"A malformed environment \begin{equation follows.",
        ):
            with self.subTest(source=source), self.assertRaises(ProtectionError):
                protect_latex(source)

    def test_restoration_validates_manifest_and_reserved_syntax(self) -> None:
        source = protect_latex(r"Use $x$.")
        tampered = replace(source.spans[0], raw="$y$")
        with self.assertRaisesRegex(ProtectionError, "hash mismatch"):
            restore_latex(source.masked, [tampered])
        with self.assertRaisesRegex(ProtectionError, "malformed"):
            restore_latex("Use <<MATH_10000>>.", source.spans)
        with self.assertRaises(ProtectionError):
            mask_target_from_source(source, r"Use $x$ and <<REF_bad>>.")


if __name__ == "__main__":
    unittest.main()
