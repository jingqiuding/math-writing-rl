"""Rebuild the frozen Qwen3.6 SFT data and source-only evaluation cohort."""
import argparse
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from mathwriting_rl.earlyscirev import prepare_earlyscirev
from mathwriting_rl.io import atomic_write_jsonl, read_jsonl, sha256_file


HUB = "https://huggingface.co/datasets/"
REVISIONS = "EarlySciRev_llm_filtered.jsonl"
METADATA = "arxiv-metadata.parquet"
SOURCES = {
    REVISIONS: (
        "taln-ls2n/EarlySciRev/resolve/9cce6e037f7c3ddc541472ddd4cac4ec6ed409da/"
        "EarlySciRev_llm_filtered.jsonl",
        "c8564f4bbbc6ed620a04bbc5f25bb6f92a41525190da69c44abe086dad9eb90d",
    ),
    METADATA: (
        "secemp9/arxiv-complete/resolve/43a1911887d407d4f1628a12c382e7824bc9fe86/"
        "metadata/train-00000-of-00001.parquet",
        "7f7bea788af318a3f0fed1c446303c725d339c2cb189ede4412aeadd0ab9bf1f",
    ),
}
CATEGORIES = ["cs.CC", "cs.CG", "cs.DM", "cs.DS", "cs.FL", "cs.GT", "cs.LO"]
DATASET_DIGESTS = {
    "manifest.json": "4fcef842deafd5023d06d15d4d485e92401072a558555ab3d8a8e6e2ed04c97f",
    "sft/train.jsonl": "ec3c64f08dd541fd00e7fbad90396bdf15e1c3bbea409cf51ba0cb1c41699e36",
    "sft/validation.jsonl": "61c253347b080d86dfe92e8348fbcc7532b3e5ed5d3669ecca0d74a1d900f51f",
    "sft/test.jsonl": "96382357f6a9bbb299b2bc1888ea4895a4c281a0c12e6cd7470d579e1898e1d7",
}
COHORT_DIGEST = "5839bffe11cdee18ccb09cfbb3692419b9f506b0b38d66fd5c302c9c67348342"
# Recorded order, indexed from zero in the digest-verified test shard.
COHORT_INDICES = (
    78, 157, 85, 30, 122, 174, 103, 70, 111, 129, 137, 31, 133, 49, 53, 138,
    140, 116, 1, 88, 108, 156, 162, 161, 57, 213, 46, 2, 172, 93, 120, 51,
    158, 118, 36,
)


def verify(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def get_source(raw_dir: Path, name: str, download: bool) -> Path:
    location, digest = SOURCES[name]
    path = raw_dir / name
    if path.exists():
        verify(path, digest)
        return path
    if not download:
        raise FileNotFoundError(f"{path} is missing. Use --download or supply --raw-dir.")
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} to {raw_dir}", flush=True)
    with tempfile.TemporaryDirectory(dir=raw_dir) as tmp:
        partial = Path(tmp) / name
        with urlopen(HUB + location, timeout=120) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        verify(partial, digest)
        partial.replace(path)
    return path


def cohort_record(row: dict) -> dict:
    return {
        "id": row["id"],
        "group_id": row["group_id"],
        "draft": row["source_text"],
        "source_masked": row["source_masked"],
        "locked_spans": row["locked_spans"],
        "expected_placeholders": row["expected_placeholders"],
        "review_required": False,
    }


def rebuild(raw_dir: Path, out: Path, download: bool) -> None:
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    revisions = get_source(raw_dir, REVISIONS, download)
    metadata = get_source(raw_dir, METADATA, download)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "rebuilt"
        dataset = stage / "dataset"
        print("Rebuilding shards from verified inputs", flush=True)
        prepare_earlyscirev(revisions, metadata, dataset, categories=CATEGORIES, author_targets=True)
        for name, digest in DATASET_DIGESTS.items():
            verify(dataset / name, digest)
        test = list(read_jsonl(dataset / "sft/test.jsonl"))
        atomic_write_jsonl(stage / "cohort.jsonl", (cohort_record(test[i]) for i in COHORT_INDICES))
        verify(stage / "cohort.jsonl", COHORT_DIGEST)
        stage.rename(out)
    print(f"Verified the manifest, all three SFT shards, and the 35 source-only inputs in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("runs/qwen36-rebuilt"))
    parser.add_argument("--download", action="store_true", help="fetch missing upstream files (2.33 GB)")
    args = parser.parse_args()
    rebuild(args.raw_dir, args.out, args.download)
