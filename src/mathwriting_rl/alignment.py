from __future__ import annotations

import hashlib
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .io import atomic_write_json, atomic_write_jsonl, read_jsonl, sha256_file


_BLANK_LINES = re.compile(r"\n\s*\n+")
_SPACE = re.compile(r"\s+")
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_MATH_CHARS = re.compile(r"[∀∃∈∉∑∏∫≤≥≠≈∞√α-ωΑ-Ω]")


@dataclass(frozen=True)
class Paragraph:
    text: str
    page: int
    ordinal: int


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _verified_artifact_path(pair: Mapping[str, Any], side: str) -> Path:
    collector_run = pair.get("collector_run")
    artifact = pair.get(side)
    if not isinstance(collector_run, str) or not isinstance(artifact, Mapping):
        raise ValueError(f"{side} artifact provenance is missing")
    path_value = artifact.get("path")
    expected_hash = artifact.get("sha256")
    if not isinstance(path_value, str) or not isinstance(expected_hash, str):
        raise ValueError(f"{side} artifact path or hash is missing")
    blob_root = (Path(collector_run).resolve() / "blobs").resolve()
    path = Path(path_value).resolve()
    if not _under(path, blob_root):
        raise ValueError(f"{side} artifact path escapes the collector blob root")
    if not path.is_file():
        raise ValueError(f"{side} artifact does not exist")
    if sha256_file(path) != expected_hash:
        raise ValueError(f"{side} artifact hash mismatch")
    if artifact.get("field") != "pdf":
        raise ValueError(f"{side} artifact is not marked as a PDF")
    with path.open("rb") as handle:
        if not handle.read(1024).lstrip().startswith(b"%PDF-"):
            raise ValueError(f"{side} artifact is not a PDF")
    return path


def extract_pdf_text(path: Path, *, pdftotext: str = "pdftotext") -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "paper.txt"
        result = subprocess.run(
            [pdftotext, "-layout", "-enc", "UTF-8", str(path), str(output)],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if result.returncode != 0:
            raise RuntimeError(f"pdftotext failed: {result.stderr.strip()[:1000]}")
        return output.read_text(encoding="utf-8", errors="strict")


def split_pdf_paragraphs(text: str, *, minimum_characters: int = 40) -> list[Paragraph]:
    paragraphs: list[Paragraph] = []
    ordinal = 0
    for page_index, page in enumerate(text.split("\f"), start=1):
        for block in _BLANK_LINES.split(page):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if not lines:
                continue
            normalized = _SPACE.sub(" ", " ".join(lines)).strip()
            if len(normalized) < minimum_characters:
                continue
            paragraphs.append(Paragraph(normalized, page_index, ordinal))
            ordinal += 1
    return paragraphs


def paragraph_similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left.casefold(), right.casefold(), autojunk=False).ratio()


def align_paragraphs(
    before: Sequence[Paragraph],
    after: Sequence[Paragraph],
    *,
    minimum_similarity: float = 0.45,
    gap_penalty: float = -0.18,
) -> list[tuple[Paragraph, Paragraph, float]]:
    if not math.isfinite(minimum_similarity) or not 0.0 <= minimum_similarity <= 1.0:
        raise ValueError("minimum_similarity must be between zero and one")
    if not math.isfinite(gap_penalty) or gap_penalty > 0.0:
        raise ValueError("gap_penalty must be finite and nonpositive")
    n = len(before)
    m = len(after)
    scores = [[0.0] * (m + 1) for _ in range(n + 1)]
    choices = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        scores[i][0] = scores[i - 1][0] + gap_penalty
        choices[i][0] = "up"
    for j in range(1, m + 1):
        scores[0][j] = scores[0][j - 1] + gap_penalty
        choices[0][j] = "left"

    similarities: dict[tuple[int, int], float] = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            similarity = paragraph_similarity(before[i - 1].text, after[j - 1].text)
            similarities[(i, j)] = similarity
            diagonal = scores[i - 1][j - 1] + (
                similarity if similarity >= minimum_similarity else -1.0
            )
            up = scores[i - 1][j] + gap_penalty
            left = scores[i][j - 1] + gap_penalty
            best = max((diagonal, "diag"), (up, "up"), (left, "left"))
            scores[i][j], choices[i][j] = best

    aligned: list[tuple[Paragraph, Paragraph, float]] = []
    i, j = n, m
    while i > 0 or j > 0:
        choice = choices[i][j]
        if choice == "diag":
            similarity = similarities[(i, j)]
            if similarity >= minimum_similarity:
                aligned.append((before[i - 1], after[j - 1], similarity))
            i -= 1
            j -= 1
        elif choice == "up":
            i -= 1
        else:
            j -= 1
    aligned.reverse()
    return aligned


def _fingerprint(text: str) -> dict[str, Any]:
    return {
        "numbers": _NUMBER.findall(text),
        "math_characters": _MATH_CHARS.findall(text),
        "hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def build_alignment_queue(
    resolved_pairs_path: Path,
    output_path: Path,
    *,
    extractor: Callable[[Path], str] = extract_pdf_text,
    minimum_similarity: float = 0.45,
    maximum_similarity: float = 0.995,
) -> dict[str, Any]:
    if not math.isfinite(maximum_similarity) or not (
        minimum_similarity <= maximum_similarity <= 1.0
    ):
        raise ValueError(
            "maximum_similarity must be between minimum_similarity and one"
        )
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    seen_candidates: set[str] = set()
    seen_examples: set[str] = set()
    for pair in read_jsonl(resolved_pairs_path):
        try:
            if pair.get("schema_version") != 1:
                raise ValueError("unsupported resolved-pair schema")
            candidate_id = pair.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValueError("candidate id is missing")
            if candidate_id in seen_candidates:
                raise ValueError("duplicate candidate id")
            seen_candidates.add(candidate_id)
            before_path = _verified_artifact_path(pair, "before")
            after_path = _verified_artifact_path(pair, "after")
            if pair["before"]["sha256"] == pair["after"]["sha256"]:
                raise ValueError("candidate artifacts are identical")
            before_text = extractor(before_path)
            after_text = extractor(after_path)
            before_paragraphs = split_pdf_paragraphs(before_text)
            after_paragraphs = split_pdf_paragraphs(after_text)
            alignments = align_paragraphs(
                before_paragraphs,
                after_paragraphs,
                minimum_similarity=minimum_similarity,
            )
            for before, after, similarity in alignments:
                if before.text == after.text or similarity > maximum_similarity:
                    continue
                before_fp = _fingerprint(before.text)
                after_fp = _fingerprint(after.text)
                flags = ["pdf_math_parse_ambiguous", "human_fidelity_review_required"]
                if before_fp["numbers"] != after_fp["numbers"]:
                    flags.append("numbers_changed")
                if before_fp["math_characters"] != after_fp["math_characters"]:
                    flags.append("math_character_fingerprint_changed")
                example_id = hashlib.sha256(
                    f"{candidate_id}\0{before.ordinal}\0{after.ordinal}\0"
                    f"{before_fp['hash']}\0{after_fp['hash']}".encode()
                ).hexdigest()[:24]
                if example_id in seen_examples:
                    raise ValueError(f"duplicate aligned example id {example_id}")
                seen_examples.add(example_id)
                rows.append(
                    {
                        "schema_version": 1,
                        "example_id": example_id,
                        "candidate_id": candidate_id,
                        "paper_id": pair["paper_id"],
                        "venue_id": pair["venue_id"],
                        "before_text": before.text,
                        "after_text": after.text,
                        "before_locator": {
                            "page": before.page,
                            "paragraph": before.ordinal,
                        },
                        "after_locator": {
                            "page": after.page,
                            "paragraph": after.ordinal,
                        },
                        "alignment": {
                            "method": "global_sequence_alignment_v1",
                            "similarity": similarity,
                        },
                        "fingerprints": {"before": before_fp, "after": after_fp},
                        "review_evidence": pair.get("review_evidence", []),
                        "automatic_flags": flags,
                        "provenance": {
                            "before": pair["before"],
                            "after": pair["after"],
                            "collector_manifest_sha256": pair.get(
                                "collector_manifest_sha256"
                            ),
                            "extractor": (
                                f"{getattr(extractor, '__module__', '<unknown>')}."
                                f"{getattr(extractor, '__qualname__', type(extractor).__name__)}"
                            ),
                        },
                    }
                )
        except Exception as exc:
            failures.append(
                {"candidate_id": pair.get("candidate_id"), "reason": str(exc)[:1000]}
            )
    atomic_write_jsonl(output_path, rows)
    atomic_write_jsonl(output_path.with_name("alignment_failures.jsonl"), failures)
    summary = {"aligned_passages": len(rows), "failed_pairs": len(failures)}
    atomic_write_json(output_path.with_name("alignment_summary.json"), summary)
    return summary
