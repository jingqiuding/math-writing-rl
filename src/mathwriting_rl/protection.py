from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, Sequence


PLACEHOLDER_RE = re.compile(r"<<(?P<kind>MATH|CITE|REF|LABEL)_(?P<index>\d{4})>>")
RESERVED_PLACEHOLDER_PREFIX_RE = re.compile(
    r"<<(?:MATH|CITE|REF|LABEL)_", re.IGNORECASE
)
_COMMANDS = {
    "cite": "CITE",
    "citep": "CITE",
    "citet": "CITE",
    "citealp": "CITE",
    "citeauthor": "CITE",
    "parencite": "CITE",
    "textcite": "CITE",
    "ref": "REF",
    "eqref": "REF",
    "autoref": "REF",
    "cref": "REF",
    "Cref": "REF",
    "pageref": "REF",
    "label": "LABEL",
}
_MATH_ENVIRONMENTS = {
    "align",
    "align*",
    "alignat",
    "alignat*",
    "equation",
    "equation*",
    "eqnarray",
    "eqnarray*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "displaymath",
    "math",
    "flalign",
    "flalign*",
    "split",
    "array",
    "cases",
    "matrix",
    "matrix*",
    "pmatrix",
    "pmatrix*",
    "bmatrix",
    "bmatrix*",
    "Bmatrix",
    "Bmatrix*",
    "vmatrix",
    "vmatrix*",
    "Vmatrix",
    "Vmatrix*",
    "smallmatrix",
}


class ProtectionError(ValueError):
    pass


@dataclass(frozen=True)
class LockedSpan:
    placeholder: str
    kind: str
    raw: str
    start: int
    end: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "placeholder": self.placeholder,
            "kind": self.kind,
            "raw": self.raw,
            "start": self.start,
            "end": self.end,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class ProtectedText:
    original: str
    masked: str
    spans: tuple[LockedSpan, ...]

    @property
    def placeholders(self) -> tuple[str, ...]:
        return tuple(span.placeholder for span in self.spans)

    def mapping_text(self) -> str:
        if not self.spans:
            return "(none)"
        return "\n".join(f"{span.placeholder} := {span.raw}" for span in self.spans)

    def to_dict(self) -> dict[str, object]:
        return {
            "original": self.original,
            "masked": self.masked,
            "spans": [span.to_dict() for span in self.spans],
        }


def _escaped(text: str, index: int) -> bool:
    backslashes = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return backslashes % 2 == 1


def _in_comment(text: str, index: int) -> bool:
    line_start = text.rfind("\n", 0, index) + 1
    cursor = text.find("%", line_start, index)
    while cursor >= 0:
        if not _escaped(text, cursor):
            return True
        cursor = text.find("%", cursor + 1, index)
    return False


def _find_delimiter(text: str, start: int, delimiter: str) -> int | None:
    cursor = start
    while True:
        found = text.find(delimiter, cursor)
        if found < 0:
            return None
        if not _escaped(text, found) and not _in_comment(text, found):
            return found
        cursor = found + max(1, len(delimiter))


def _balanced_end(text: str, start: int, opening: str, closing: str) -> int | None:
    if start >= len(text) or text[start] != opening:
        return None
    depth = 0
    cursor = start
    while cursor < len(text):
        character = text[cursor]
        if character == "%" and not _escaped(text, cursor):
            newline = text.find("\n", cursor)
            cursor = len(text) if newline < 0 else newline + 1
            continue
        if character == opening and not _escaped(text, cursor):
            depth += 1
        elif character == closing and not _escaped(text, cursor):
            depth -= 1
            if depth == 0:
                return cursor + 1
        cursor += 1
    return None


def _parse_braced(text: str, start: int) -> tuple[str, int] | None:
    end = _balanced_end(text, start, "{", "}")
    if end is None:
        return None
    return text[start + 1 : end - 1], end


def _command_span(text: str, start: int) -> tuple[int, str] | None:
    if text[start] != "\\" or _escaped(text, start):
        return None
    cursor = start + 1
    while cursor < len(text) and text[cursor].isalpha():
        cursor += 1
    name = text[start + 1 : cursor]
    kind = _COMMANDS.get(name)
    if kind is None:
        return None
    if cursor < len(text) and text[cursor] == "*":
        cursor += 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    while cursor < len(text) and text[cursor] == "[":
        optional_end = _balanced_end(text, cursor, "[", "]")
        if optional_end is None:
            raise ProtectionError(
                f"unclosed optional argument for \\{name} at offset {start}"
            )
        cursor = optional_end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
    mandatory = _parse_braced(text, cursor)
    if mandatory is None:
        raise ProtectionError(f"missing or unclosed argument for \\{name} at offset {start}")
    _, end = mandatory
    return end, kind


def _environment_span(text: str, start: int) -> int | None:
    if not text.startswith("\\begin", start) or _escaped(text, start):
        return None
    cursor = start + len("\\begin")
    if cursor < len(text) and text[cursor].isalpha():
        return None
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    parsed = _parse_braced(text, cursor)
    if parsed is None:
        raise ProtectionError(f"missing or unclosed \\begin argument at offset {start}")
    environment, opening_end = parsed
    if environment not in _MATH_ENVIRONMENTS:
        return None
    opening = f"\\begin{{{environment}}}"
    closing = f"\\end{{{environment}}}"
    depth = 1
    cursor = opening_end
    while cursor < len(text):
        next_open = text.find(opening, cursor)
        next_close = text.find(closing, cursor)
        candidates = [value for value in (next_open, next_close) if value >= 0]
        if not candidates:
            raise ProtectionError(
                f"unclosed {environment} math environment at offset {start}"
            )
        found = min(candidates)
        if _escaped(text, found) or _in_comment(text, found):
            cursor = found + 1
            continue
        if found == next_open:
            depth += 1
            cursor = found + len(opening)
        else:
            depth -= 1
            cursor = found + len(closing)
            if depth == 0:
                return cursor
    raise ProtectionError(f"unclosed {environment} math environment at offset {start}")


def scan_locked_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    while cursor < len(text):
        if _in_comment(text, cursor):
            newline = text.find("\n", cursor)
            cursor = len(text) if newline < 0 else newline + 1
            continue

        environment_end = _environment_span(text, cursor)
        if environment_end is not None:
            spans.append((cursor, environment_end, "MATH"))
            cursor = environment_end
            continue

        if text.startswith("\\(", cursor) and not _escaped(text, cursor):
            end = _find_delimiter(text, cursor + 2, "\\)")
            if end is None:
                raise ProtectionError(f"unclosed \\( math span at offset {cursor}")
            spans.append((cursor, end + 2, "MATH"))
            cursor = end + 2
            continue
        if text.startswith("\\[", cursor) and not _escaped(text, cursor):
            end = _find_delimiter(text, cursor + 2, "\\]")
            if end is None:
                raise ProtectionError(f"unclosed \\[ math span at offset {cursor}")
            spans.append((cursor, end + 2, "MATH"))
            cursor = end + 2
            continue

        if text[cursor] == "$" and not _escaped(text, cursor):
            delimiter = "$$" if text.startswith("$$", cursor) else "$"
            end = _find_delimiter(text, cursor + len(delimiter), delimiter)
            if end is None:
                raise ProtectionError(f"unclosed {delimiter} math span at offset {cursor}")
            spans.append((cursor, end + len(delimiter), "MATH"))
            cursor = end + len(delimiter)
            continue

        command = _command_span(text, cursor)
        if command is not None:
            end, kind = command
            spans.append((cursor, end, kind))
            cursor = end
            continue
        cursor += 1
    return spans


def protect_latex(text: str) -> ProtectedText:
    if RESERVED_PLACEHOLDER_PREFIX_RE.search(text):
        raise ProtectionError("input already contains a reserved placeholder")
    raw_spans = scan_locked_spans(text)
    counters: dict[str, int] = {"MATH": 0, "CITE": 0, "REF": 0, "LABEL": 0}
    locked: list[LockedSpan] = []
    output: list[str] = []
    cursor = 0
    for start, end, kind in raw_spans:
        output.append(text[cursor:start])
        if counters[kind] >= 10_000:
            raise ProtectionError(f"too many {kind} spans for placeholder namespace")
        placeholder = f"<<{kind}_{counters[kind]:04d}>>"
        counters[kind] += 1
        raw = text[start:end]
        locked.append(
            LockedSpan(
                placeholder=placeholder,
                kind=kind,
                raw=raw,
                start=start,
                end=end,
                sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            )
        )
        output.append(placeholder)
        cursor = end
    output.append(text[cursor:])
    return ProtectedText(text, "".join(output), tuple(locked))


def mask_target_from_source(source: ProtectedText, target: str) -> str:
    _validate_locked_spans(source.spans)
    if restore_latex(source.masked, source.spans) != source.original:
        raise ProtectionError("protected source does not round-trip to its original text")
    if RESERVED_PLACEHOLDER_PREFIX_RE.search(target):
        raise ProtectionError("target already contains a reserved placeholder")
    matches: list[tuple[int, int, str]] = []
    cursor = 0
    for span in source.spans:
        found = target.find(span.raw, cursor)
        if found < 0:
            raise ProtectionError(f"target does not preserve {span.placeholder} byte-for-byte")
        matches.append((found, found + len(span.raw), span.placeholder))
        cursor = found + len(span.raw)
    output: list[str] = []
    cursor = 0
    for start, end, placeholder in matches:
        output.append(target[cursor:start])
        output.append(placeholder)
        cursor = end
    output.append(target[cursor:])
    masked = "".join(output)
    if scan_locked_spans(masked):
        raise ProtectionError("target adds or duplicates a locked LaTeX span")
    return masked


def restore_latex(
    masked: str, spans: Sequence[LockedSpan], *, require_order: bool = True
) -> str:
    _validate_locked_spans(spans)
    expected = [span.placeholder for span in spans]
    actual = [match.group(0) for match in PLACEHOLDER_RE.finditer(masked)]
    residual = PLACEHOLDER_RE.sub("", masked)
    if RESERVED_PLACEHOLDER_PREFIX_RE.search(residual):
        raise ProtectionError("malformed or unsupported reserved placeholder")
    if set(actual) != set(expected):
        unknown = sorted(set(actual) - set(expected))
        missing = sorted(set(expected) - set(actual))
        raise ProtectionError(f"placeholder mismatch; missing={missing}, unknown={unknown}")
    duplicate = [placeholder for placeholder in expected if actual.count(placeholder) != 1]
    if duplicate:
        raise ProtectionError(f"placeholders must occur exactly once: {duplicate}")
    if require_order and actual != expected:
        raise ProtectionError("placeholder order changed")
    restored = masked
    for span in spans:
        restored = restored.replace(span.placeholder, span.raw)
    return restored


def _validate_locked_spans(spans: Sequence[LockedSpan]) -> None:
    placeholders: set[str] = set()
    counters: dict[str, int] = {"MATH": 0, "CITE": 0, "REF": 0, "LABEL": 0}
    previous_end = 0
    for span in spans:
        match = PLACEHOLDER_RE.fullmatch(span.placeholder)
        if match is None or match.group("kind") != span.kind:
            raise ProtectionError(f"invalid locked-span placeholder {span.placeholder!r}")
        if int(match.group("index")) != counters[span.kind]:
            raise ProtectionError(f"noncanonical index for {span.placeholder}")
        counters[span.kind] += 1
        if span.placeholder in placeholders:
            raise ProtectionError(f"duplicate locked-span placeholder {span.placeholder}")
        placeholders.add(span.placeholder)
        if span.start < previous_end or span.end < span.start:
            raise ProtectionError(f"invalid offsets for {span.placeholder}")
        if span.end - span.start != len(span.raw):
            raise ProtectionError(f"offset length mismatch for {span.placeholder}")
        previous_end = span.end
        digest = hashlib.sha256(span.raw.encode("utf-8")).hexdigest()
        if digest != span.sha256:
            raise ProtectionError(f"locked-span hash mismatch for {span.placeholder}")


def spans_from_dicts(rows: Iterable[dict[str, object]]) -> tuple[LockedSpan, ...]:
    spans = tuple(
        LockedSpan(
            placeholder=str(row["placeholder"]),
            kind=str(row["kind"]),
            raw=str(row["raw"]),
            start=int(row["start"]),
            end=int(row["end"]),
            sha256=str(row["sha256"]),
        )
        for row in rows
    )
    _validate_locked_spans(spans)
    return spans
