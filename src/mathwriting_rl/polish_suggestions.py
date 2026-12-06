"""Convert a model rewrite into independently reviewable, source-anchored suggestions."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from .fidelity import validate_masked_edit
from .protection import ProtectionError, protect_latex


_SENTENCE_BREAK = re.compile(r"""[.!?]["'”’)]*(?=\s)|\n[ \t]*\n""")
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|et al|fig|eq|sec|cf|vs|dr)\.$", re.I)
_QUALIFIER = re.compile(
    r"\b(?:if|only|assuming|assume[ds]?|provided|must|may|always|strictly|"
    r"maximum|maximal|minimum|minimal|expected|expectation|probability|"
    r"deterministic|randomized|connected|independent|worst[- ]case)\b", re.I
)
_META = re.compile(
    r"^\s*(?:```|#{1,6}\s|(?:sure|certainly)[,!]|(?:here (?:is|are)|here['’]s) (?:the|a|an|your) "
    r"(?:polished|revised|edited|revision|rewrite)|(?:polished|revised|edited) "
    r"(?:passage|paragraph|version|text)\s*:|(?:changes made|explanation)\s*:|"
    r"NEEDS_REVIEW\b|<(?:\|assistant\||\|user\|)>)", re.I | re.M
)
_COMMENT = re.compile(r"^(?:[^\\%\n]|\\[^\n])*%[^\n]*(?:\n|$)", re.M)
_TEX_ESCAPE = re.compile(r"\\(?:[A-Za-z@]+\*?|[^\n])")
_TEX_OPTIONS = re.compile(r"\\[A-Za-z@]+\*?[ \t]*(?:\[[^\]\n]*\][ \t]*)+")
_WORD = re.compile(r"\w+", re.UNICODE)
_VARIABLE = re.compile(r"(?<![\w\\])[b-zB-HJ-Z](?!\w)")
_REPEATED_WORD = re.compile(r"\b(\w+)(?:\s+\1){3,}\b", re.I)
_SENTENCE_END = re.compile(r"""[.!?]["”’')]*$""")


def _math_characters(text: str) -> list[str]:
    return [c for c in text if unicodedata.category(c) == "Sm" or "GREEK" in unicodedata.name(c, "")]


def _braced_groups(text: str) -> list[str]:
    """Protect arguments of additional LaTeX commands, including nested braces."""
    groups = []
    depth = 0
    for token in re.finditer(r"\\.|[{}]", text):
        if token[0] == "{":
            if depth == 0:
                start = token.start()
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if depth < 0:
                raise ProtectionError("unbalanced closing brace")
            if depth == 0:
                groups.append(text[start:token.end()])
    if depth:
        raise ProtectionError("unclosed brace")
    return groups


def _keeps_content(source: str, candidate: str) -> bool:
    try:
        before, after = protect_latex(source), protect_latex(candidate)
        if [(s.kind, s.raw) for s in before.spans] != [(s.kind, s.raw) for s in after.spans]:
            return False
        if not validate_masked_edit(before.masked, after.masked, before.placeholders).passed:
            return False
        # An unescaped percent can hide the rest of a TeX source line. Keep the
        # whole commented line so moving its newline cannot expose unfinished prose.
        if _COMMENT.findall(before.masked) != _COMMENT.findall(after.masked):
            return False
        old = _COMMENT.sub("", before.masked)
        new = _COMMENT.sub("", after.masked)
        if _braced_groups(old) != _braced_groups(new):
            return False
        if _TEX_ESCAPE.findall(old) != _TEX_ESCAPE.findall(new):
            return False
        if _TEX_OPTIONS.findall(old) != _TEX_OPTIONS.findall(new):
            return False
        if _QUALIFIER.findall(old.casefold()) != _QUALIFIER.findall(new.casefold()):
            return False
        if _VARIABLE.findall(old) != _VARIABLE.findall(new):
            return False
        if _META.findall(source) != _META.findall(candidate):
            return False
        if _REPEATED_WORD.search(new) and not _REPEATED_WORD.search(old):
            return False
        if _math_characters(old) != _math_characters(new):
            return False
        if _SENTENCE_END.search(source.rstrip()) and not _SENTENCE_END.search(candidate.rstrip()):
            return False
        left, right = (Counter(_WORD.findall(t.casefold())) for t in (old, new))
        return (left & right).total() >= min(left.total(), right.total()) / 3
    except ProtectionError:
        return False


def _sentences(text: str) -> tuple[list[str], list[int]]:
    # Never split inside a protected equation/citation, even if it contains
    # sentence punctuation. The offsets returned here index the raw input.
    spans = iter(protect_latex(text).spans)
    span = next(spans, None)
    offsets = [0]
    for match in _SENTENCE_BREAK.finditer(text):
        while span and span.end <= match.start():
            span = next(spans, None)
        if span and span.start <= match.start():
            continue
        if match[0] == "." and _ABBREVIATION.search(text[max(0, match.start() - 10):match.end()]):
            continue
        if match.end() < len(text):
            offsets.append(match.end())
    offsets.append(len(text))
    return [text[a:b] for a, b in zip(offsets, offsets[1:])], offsets


def _suggestions(source: str, candidate: str) -> list[dict] | None:
    if not _keeps_content(source, candidate):
        return None
    old, offsets = _sentences(source)
    new, _ = _sentences(candidate)
    result = []
    for tag, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        # A pure insertion or deletion of a whole sentence can add/drop a claim.
        if tag != "replace":
            return None
        previous, revised = "".join(old[a:b]), "".join(new[c:d])
        if previous.split() == revised.split():
            continue
        # Validate each independently applicable hunk as well as the complete edit.
        if not _keeps_content(previous, revised):
            return None
        start, end = offsets[a], offsets[b]
        while previous and revised and previous[0].isspace() and previous[0] == revised[0]:
            start += 1
            previous, revised = previous[1:], revised[1:]
        while previous and revised and previous[-1].isspace() and previous[-1] == revised[-1]:
            end -= 1
            previous, revised = previous[:-1], revised[:-1]
        result.append({"start": start, "end": end, "original": previous, "replacement": revised})
    return result


def suggest_from_candidates(source: str, candidates: list[str]) -> dict:
    """Offer the first distinct candidate whose complete rewrite and hunks pass."""
    if not candidates:
        return {"suggestions": [], "message": "The model returned no reviewable suggestion."}
    rejected = False
    # Generation strips surrounding whitespace. Preserve the user's exact margins.
    left = source[:len(source) - len(source.lstrip())]
    right = source[len(source.rstrip()):]
    for candidate in candidates:
        if not candidate or candidate.split() == source.split():
            continue
        hunks = _suggestions(source, left + candidate.strip() + right)
        if hunks:
            return {"suggestions": hunks, "message": "Review the proposed wording in context."}
        rejected |= hunks is None
    message = "The model proposed no wording changes."
    if rejected:
        message = "The proposed wording did not pass the content-preservation checks."
    return {"suggestions": [], "message": message}
