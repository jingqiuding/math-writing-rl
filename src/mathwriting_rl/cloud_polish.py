"""Use the editor's training prompt and locked-span contract with hosted models."""

from collections.abc import Callable

from .datasets import editor_prompt
from .protection import ProtectionError, protect_latex, restore_latex


def generate_cloud_edit(text: str, complete: Callable[[str], str]) -> list[str]:
    """Request one rewrite; the caller screens restored candidates before display."""
    protected = protect_latex(text)
    prompt = editor_prompt(protected.masked, protected.mapping_text())
    candidate = complete(prompt).strip()
    if not candidate:
        raise RuntimeError("The model returned an empty edit. Try again.")
    if candidate == "NEEDS_REVIEW":
        return []
    if "<think>" in candidate or "</think>" in candidate:
        return []
    try:
        return [restore_latex(candidate, protected.spans)]
    except ProtectionError:
        return []
