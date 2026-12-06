"""Audit the fixed TCS corpus and Qwen completion masks without loading model weights."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from mathwriting_rl.config import load_model_config
from mathwriting_rl.io import atomic_write_json, canonical_json_bytes, read_json, read_jsonl, sha256_bytes, sha256_file


DATASET_FINGERPRINT = "414bbe979743af462add5ea835c8eb44b4ff743b268868a78d50d0aaac5bc989"
MODEL_REVISION = "1cda14dd71a3f47115850eb790f416f165da1cb5"
LOCAL_TOKENIZER_HASHES = {
    "config.json": "69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c",
    "chat_template.jinja": "1b8361565cc35d47551d342214cff341c0f1a9685ce529c7ce31de0ed3616248",
    "tokenizer_config.json": "a39230de929388c748904265340616449f3bdeeb324d99385c6243d0577f98ed",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
}


def audit_split(rows, tokenizer, max_length):
    stats = {"rows": len(rows), "papers": len({row["group_id"] for row in rows}),
             "max_sequence_tokens": 0, "max_prompt_tokens": 0,
             "truncated_targets": 0, "zero_target_rows": 0}
    options = {"enable_thinking": False, "tokenize": True, "return_dict": True}
    for row in rows:
        prompt, completion = row["prompt"], row["completion"]
        prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, **options)["input_ids"]
        full = tokenizer.apply_chat_template(prompt + completion, **options)["input_ids"]
        if full[:len(prefix)] != prefix:
            raise ValueError(f"{row['id']}: training and inference token prefixes differ")
        suffix = full[len(prefix):]
        eos = tokenizer.eos_token_id
        if eos not in suffix or suffix.index(eos) == 0:
            raise ValueError(f"{row['id']}: missing target or assistant EOS")
        eos_index = suffix.index(eos)
        text = tokenizer.decode(suffix[:eos_index], clean_up_tokenization_spaces=False)
        if text != completion[0]["content"].strip():
            raise ValueError(f"{row['id']}: supervised tokens differ from the reference edit")
        stats["truncated_targets"] += int(len(prefix) + eos_index >= max_length)
        stats["zero_target_rows"] += int(len(prefix) >= max_length)
        stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], len(prefix))
        if len(full) > stats["max_sequence_tokens"]:
            stats.update(max_sequence_tokens=len(full), longest_row_id=row["id"])
    return stats


def verify_splits(dataset_dir, cohort_path):
    manifest = read_json(dataset_dir / "manifest.json")
    fingerprint = manifest.pop("dataset_fingerprint")
    if fingerprint != DATASET_FINGERPRINT or sha256_bytes(canonical_json_bytes(manifest)) != fingerprint:
        raise ValueError("expected the frozen tcs-broad-v1 manifest from the OLMo SFT experiment")
    splits = {}
    seen_papers = set()
    for split in ("train", "validation", "test"):
        shard = manifest["shards"]["sft"][split]
        path = dataset_dir / "sft" / f"{split}.jsonl"
        if sha256_file(path) != shard["sha256"]:
            raise ValueError(f"{split} shard checksum differs from its manifest")
        rows = list(read_jsonl(path))
        papers = {row["group_id"] for row in rows}
        if len(rows) != shard["rows"] or papers & seen_papers:
            raise ValueError(f"{split}: mismatched row count or paper overlap")
        seen_papers.update(papers)
        splits[split] = rows
    cohort = list(read_jsonl(cohort_path))
    if len(cohort) != 35 or len({row["group_id"] for row in cohort}) != len(cohort):
        raise ValueError("expected a cohort of 35 distinct test papers")
    test_rows = {row["id"]: row for row in splits["test"]}
    for sample in cohort:
        row = test_rows.get(sample["id"])
        if not row or (row["group_id"], row["source_text"]) != (sample["group_id"], sample["draft"]):
            raise ValueError("cohort source does not match a held-out test revision")
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("configs/experiments/qwen36-tcs/model.json"))
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--tokenizer-dir", type=Path, help="local copy of the pinned tokenizer files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")
    model = load_model_config(args.model_config)
    if (model.model_id, model.revision, model.chat_template_kwargs) != (
        "Qwen/Qwen3.6-27B", MODEL_REVISION, {"enable_thinking": False}
    ):
        parser.error("expected the pinned Qwen3.6-27B non-thinking configuration")
    splits = verify_splits(args.dataset_dir, args.cohort)
    if args.tokenizer_dir:
        for name, expected in LOCAL_TOKENIZER_HASHES.items():
            if sha256_file(args.tokenizer_dir / name) != expected:
                parser.error(f"local {name} differs from the pinned revision")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_dir or model.model_id, revision=model.revision,
        local_files_only=bool(args.tokenizer_dir), trust_remote_code=False,
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Polish the passage."}], tokenize=False,
        enable_thinking=False, add_generation_prompt=True,
    )
    if not prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("unexpected Qwen non-thinking generation boundary")
    report = {
        "model_id": model.model_id, "revision": model.revision,
        "dataset_fingerprint": DATASET_FINGERPRINT, "cohort_sha256": sha256_file(args.cohort),
        "heldout_papers": 35, "max_length": args.max_length,
        "transformers": version("transformers"), "tokenizers": version("tokenizers"),
        "splits": {k: audit_split(v, tokenizer, args.max_length) for k, v in splits.items()},
    }
    atomic_write_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
