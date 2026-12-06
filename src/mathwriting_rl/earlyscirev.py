"""Prepare EarlySciRev's author revisions for review or completion-only SFT."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from .datasets import SplitConfig, assign_split, editor_example, write_training_shards
from .io import atomic_write_json, atomic_write_jsonl, canonical_json_bytes, read_jsonl, sha256_file


DATASET_ID = "taln-ls2n/EarlySciRev"
DATASET_LICENSE = "CC-BY-NC-SA-4.0"
DEFAULT_CATEGORIES = ("cs.DS", "cs.CC")


def paper_from_paragraph(paragraph_id: str) -> str:
    """Remove the release's '-<file hash>_<paragraph>' locator and optional version."""
    if not isinstance(paragraph_id, str):
        raise ValueError("expected EarlySciRev id_parag from the LLM-filtered release")
    prefix, sep, suffix = paragraph_id.rpartition("-")
    if not sep or not prefix or not re.fullmatch(r"[0-9a-fA-F]+_\d+", suffix):
        raise ValueError(f"unrecognized EarlySciRev paragraph identifier: {paragraph_id!r}")
    return re.sub(r"v\d+$", "", prefix)


def metadata_records(path: Path) -> Iterator[dict]:
    if path.suffix != ".parquet":
        yield from read_jsonl(path)
        return
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise ValueError("Parquet metadata requires pyarrow (included in the train extra)") from exc
    with ParquetFile(path) as table:
        names = table.schema_arrow.names
        id_field = "paper_id" if "paper_id" in names else "id"
        if id_field not in names or "categories" not in names:
            raise ValueError("Parquet metadata requires a paper ID and categories")
        columns = [id_field, "categories"]
        columns.extend(key for key in ("title", "authors", "license") if key in names)
        for batch in table.iter_batches(batch_size=8192, columns=columns):
            for row in batch.to_pylist():
                row["id"] = row[id_field]
                if isinstance(row["categories"], list):
                    row["categories"] = " ".join(row["categories"])
                yield row


def prepare_earlyscirev(
    revisions: Path, metadata: Path, output: Path, *, categories: list[str],
    author_targets: bool = False, split_seed: str = "tcs-writing-v1",
) -> dict:
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    wanted = set(categories)
    if not wanted or any(not cat.strip() for cat in wanted):
        raise ValueError("at least one arXiv category is required")
    splits = SplitConfig(train=0.8, validation=0.1, test=0.1, seed=split_seed)
    splits.validate()
    source_metadata = {
        "source": DATASET_ID, "source_license": DATASET_LICENSE,
        "source_sha256": sha256_file(revisions), "metadata_sha256": sha256_file(metadata),
        "categories": sorted(wanted),
    }
    papers = {}
    for row in metadata_records(metadata):
        if not isinstance(row.get("id"), str) or not isinstance(row.get("categories"), str):
            raise ValueError("metadata requires arXiv snapshot fields id and categories")
        subjects = row["categories"].split()
        if wanted.intersection(subjects):
            paper_id = re.sub(r"v\d+$", "", row["id"])
            papers[paper_id] = {
                "arxiv_id": paper_id, "categories": subjects,
                "paper_url": f"https://arxiv.org/abs/{paper_id}",
                "title": row.get("title"), "authors": row.get("authors"),
                "paper_license": row.get("license"),
            }

    candidates = []
    rejected = []
    sft = {name: [] for name in ("train", "validation", "test")}
    seen = set()
    passage_owner: dict[bytes, str] = {}
    repeated_passages: set[bytes] = set()
    passage_keys: dict[str, set[bytes]] = {}
    counts = Counter()
    for row in read_jsonl(revisions):
        counts["paragraphs_scanned"] += 1
        paragraph_id = row.get("id_parag")
        paper_id = paper_from_paragraph(paragraph_id)
        drafts, target = row.get("candidate_comments"), row.get("final_parag")
        if not isinstance(drafts, list) or not all(isinstance(d, str) for d in drafts):
            raise ValueError(f"{paragraph_id}: expected candidate_comments as a list of strings")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{paragraph_id}: expected a nonempty final_parag")
        if paper_id not in papers:
            continue
        counts["subject_matched_paragraphs"] += 1
        for index, draft in enumerate(drafts):
            before, after = draft.strip(), target.strip()
            if not before or before == after:
                counts["empty_or_identical_pairs"] += 1
                continue
            example_id = hashlib.sha256(canonical_json_bytes([paper_id, before, after])).hexdigest()
            if example_id in seen:
                counts["duplicate_pairs"] += 1
                continue
            seen.add(example_id)
            provenance = {
                **papers[paper_id], "dataset": DATASET_ID, "dataset_license": DATASET_LICENSE,
                "id_parag": paragraph_id, "candidate_index": index,
                "target_origin": "author_revision_llm_filtered",
            }
            if "[EQUATION]" in before or "[EQUATION]" in after:
                rejected.append({"example_id": example_id, "id_parag": paragraph_id,
                                 "reason": "upstream_equation_removed"})
                continue
            candidate = {
                "schema_version": 1, "example_id": example_id, "paper_id": paper_id,
                "before_text": before, "after_text": after, "provenance": provenance,
                "automatic_flags": ["human_fidelity_review_required"],
            }
            candidates.append(candidate)
            if author_targets:
                try:
                    example, completion = editor_example(
                        example_id, paper_id, before, after, provenance
                    )
                except ValueError as exc:
                    rejected.append({"example_id": example_id, "id_parag": paragraph_id,
                                     "reason": str(exc)})
                    continue
                example["completion"] = [{"role": "assistant", "content": completion}]
                keys = {hashlib.sha256(" ".join(text.split()).encode()).digest()
                        for text in (before, after)}
                passage_keys[example_id] = keys
                for key in keys:
                    if passage_owner.setdefault(key, paper_id) != paper_id:
                        repeated_passages.add(key)
                sft[assign_split(paper_id, splits)].append(example)

    # A passage may be reused by a different paper, including on the other side
    # of a revision. Remove every such pair so file order cannot resolve leakage.
    for split, rows in sft.items():
        retained = []
        for example in rows:
            if repeated_passages.intersection(passage_keys[example["id"]]):
                counts["cross_paper_repeated_pairs"] += 1
                rejected.append({
                    "example_id": example["id"], "id_parag": example["provenance"]["id_parag"],
                    "reason": "passage_repeated_across_papers",
                })
            else:
                retained.append(example)
        sft[split] = retained

    if not candidates:
        raise ValueError(f"no usable revision pairs for {sorted(wanted)}; counts={dict(counts)}")
    if author_targets and not sft["train"]:
        raise ValueError("no training pairs survived the filters and paper split; use more papers")
    summary = {
        **source_metadata, **counts, "candidate_pairs": len(candidates),
        "candidate_papers": len({row["paper_id"] for row in candidates}),
        "author_targets": author_targets, "rejected": len(rejected),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "prepared"
        atomic_write_jsonl(stage / "candidates.jsonl", candidates)
        if author_targets:
            manifest = write_training_shards(stage, {"sft": sft}, rejected, splits, {
                **source_metadata, "supervision": "author_revision_without_human_equivalence_labels",
            })
            summary["sft_pairs"] = manifest["counts"]["sft"]
            summary["sft_papers"] = {
                split: len({example["group_id"] for example in rows}) for split, rows in sft.items()
            }
        else:
            atomic_write_jsonl(stage / "rejected.jsonl", rejected)
        atomic_write_json(stage / "summary.json", summary)
        stage.rename(output)
    return summary
