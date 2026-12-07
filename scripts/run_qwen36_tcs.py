"""Prepare and run the paired Qwen3.6 editing experiment from the repository root."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/qwen36-tcs-v1"
INPUTS = RUN / "inputs"
CONFIGS = ROOT / "configs/experiments/qwen36-tcs"
MODEL = CONFIGS / "model.json"
TRAIN = CONFIGS / "sft.json"
COHORT = INPUTS / "cohort.jsonl"
OLMO = ROOT / "configs/models/olmo2-7b-instruct.json"
OLMO_ADAPTER_SHA256 = "544d6d6bd923df94ba153debd4fc5f79a0ec68792ef634565ebbde6433e79955"


def run(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def audit(inputs, report, tokenizer_dir=None):
    extra = ["--tokenizer-dir", tokenizer_dir] if tokenizer_dir else []
    length = json.loads(TRAIN.read_text())["trainer"]["max_length"]
    run("scripts/check_qwen36_inputs.py", "--dataset-dir", inputs / "dataset",
        "--cohort", inputs / "cohort.jsonl", "--model-config", MODEL,
        "--max-length", length, "--out", report, *extra)


def prepare(args):
    RUN.mkdir(parents=True, exist_ok=True)
    if INPUTS.exists():
        run("scripts/qwen36_evaluation.py", "prepare", "--inputs", COHORT, "--out", COHORT)
        audit(INPUTS, RUN / "preflight.json", args.tokenizer_dir)
        return
    with tempfile.TemporaryDirectory(dir=RUN) as temporary:
        staging = Path(temporary) / "inputs"
        (staging / "dataset/sft").mkdir(parents=True)
        for name in ("manifest.json", "sft/train.jsonl", "sft/validation.jsonl", "sft/test.jsonl"):
            shutil.copyfile(args.dataset_dir / name, staging / "dataset" / name)
        run("scripts/qwen36_evaluation.py", "prepare", "--inputs", args.cohort,
            "--out", staging / "cohort.jsonl")
        report = Path(temporary) / "preflight.json"
        audit(staging, report, args.tokenizer_dir)
        staging.rename(INPUTS)
        report.replace(RUN / "preflight.json")


def smoke_dataset():
    from mathwriting_rl.io import atomic_write_bytes, atomic_write_json, canonical_json_bytes
    from mathwriting_rl.io import sha256_bytes

    audit_result = json.loads((RUN / "preflight.json").read_text())
    longest = audit_result["splits"]["train"]["longest_row_id"]
    dataset = RUN / "smoke-data"
    shards = {}
    counts = {}
    with (INPUTS / "dataset/sft/train.jsonl").open("rb") as records:
        sample = next((line for line in records if json.loads(line)["id"] == longest), None)
    if sample is None:
        raise ValueError("The longest audited example is absent from the staged training data.")
    for split, payload in (("train", sample), ("validation", b"")):
        path = f"sft/{split}.jsonl"
        counts[split] = int(bool(payload))
        shards[split] = {"path": path, "rows": counts[split], "sha256": sha256_bytes(payload)}
        atomic_write_bytes(dataset / path, payload)
    manifest = {"schema_version": 1, "counts": {"sft": counts}, "shards": {"sft": shards}}
    manifest["dataset_fingerprint"] = sha256_bytes(canonical_json_bytes(manifest))
    atomic_write_json(dataset / "manifest.json", manifest)
    return str(dataset.relative_to(ROOT))


def train(smoke=False):
    config = TRAIN
    if smoke:
        settings = json.loads(TRAIN.read_text())
        settings["dataset_dir"] = smoke_dataset()
        settings["output_dir"] = str(RUN.relative_to(ROOT) / "smoke")
        settings["trainer"].update(max_steps=1, gradient_accumulation_steps=1,
                                   eval_strategy="no", eval_on_start=False, save_strategy="no",
                                   skip_memory_metrics=False)
        config = RUN / "smoke-config.json"
        config.write_text(json.dumps(settings, indent=2) + "\n")
    run("-m", "mathwriting_rl", "train", "--model-config", MODEL, "--train-config", config)
    if smoke:
        metrics = json.loads((RUN / "smoke/train_metrics.json").read_text())
        if not math.isfinite(metrics["train_loss"]) or metrics["train_loss"] <= 0:
            raise ValueError("Smoke test returned an invalid loss. Inspect the trainer log.")


def predict(output, model=MODEL, adapter=None):
    if output.exists():
        raise FileExistsError(f"Predictions already exist at {output}.")
    extra = ["--adapter", adapter] if adapter else []
    run("-m", "mathwriting_rl", "infer", "--model-config", model, "--input", COHORT,
        "--candidates", 1, "--maximum-new-tokens", 768, "--load-in-4bit", "--out", output, *extra)


def check_gpu():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("This experiment requires a CUDA GPU with BF16 support.")
    device = torch.cuda.get_device_properties(0)
    print(f"Using {device.name} ({device.total_memory / 2**30:.1f} GiB).", flush=True)


def execute(stage):
    if stage == "smoke":
        train(smoke=True)
    elif stage == "baseline":
        predict(RUN / "base.jsonl")
    elif stage == "train":
        train()
    elif stage == "evaluate":
        if not (RUN / "sft/_SUCCESS").is_file():
            raise ValueError("Complete the full SFT stage before evaluating its adapter.")
        predict(RUN / "tuned.jsonl", adapter=RUN / "sft/adapter")
    elif stage == "compare":
        run("scripts/qwen36_evaluation.py", "compare", "--inputs", COHORT,
            "--baseline", RUN / "base.jsonl", "--tuned", RUN / "tuned.jsonl", "--out", RUN / "blind")


def bundle():
    # Include only the experiment inputs and executable source. Other runs can
    # contain checkpoints, unblinding keys or generated manuscript passages.
    paths = [
        ROOT / "pyproject.toml", ROOT / "README.md", ROOT / "LICENSE",
        ROOT / "docs/margin.md", ROOT / "docs/pipeline.md", ROOT / "docs/qwen36-tcs.md",
        MODEL, TRAIN, OLMO, RUN / "preflight.json", COHORT,
        INPUTS / "dataset/manifest.json",
        *(INPUTS / f"dataset/sft/{split}.jsonl" for split in ("train", "validation", "test")),
        *(ROOT / "scripts" / name for name in
          ("run_qwen36_tcs.py", "qwen36_evaluation.py", "check_qwen36_inputs.py",
           "summarize_qwen36_run.py")),
        *sorted((ROOT / "src/mathwriting_rl").glob("*.py")),
        *sorted((ROOT / "src/mathwriting_rl/polish_ui").glob("*.*")),
    ]
    output = RUN / "qwen36-tcs-runpod.tar.gz"
    with tempfile.TemporaryDirectory(dir=RUN) as staging:
        archive = Path(staging) / output.name
        with tarfile.open(archive, "w:gz") as tar:
            for path in paths:
                tar.add(path, arcname=Path("qwen36-tcs") / path.relative_to(ROOT), recursive=False)
        archive.replace(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare", help="validate the data and stage a portable copy")
    prep.add_argument("--dataset-dir", type=Path, default=ROOT / "data/processed/tcs-broad-v1")
    prep.add_argument("--cohort", type=Path, default=ROOT /
                      "runs/writing-judge-direct-comparison/next-cohort/prompts.jsonl")
    prep.add_argument("--tokenizer-dir", type=Path, help="local pinned tokenizer for offline use")
    for stage in ("smoke", "baseline", "train", "evaluate", "compare", "gpu", "bundle"):
        stages.add_parser(stage)
    control = stages.add_parser("olmo", help="generate from the prior SFT editor on the same cohort")
    control.add_argument("--adapter", type=Path, required=True, help="expanded OLMo PEFT adapter")
    cross = stages.add_parser("compare-olmo", help="blind the OLMo and Qwen generations")
    cross.add_argument("--against", choices=("base", "tuned"), default="base")
    args = parser.parse_args()
    try:
        if args.stage == "prepare":
            prepare(args)
            return
        if not COHORT.is_file():
            raise FileNotFoundError("Prepare the experiment inputs first.")
        if args.stage == "bundle":
            bundle()
            return
        if args.stage == "compare-olmo":
            run("scripts/qwen36_evaluation.py", "compare", "--inputs", COHORT,
                "--baseline", RUN / "olmo.jsonl", "--tuned", RUN / f"{args.against}.jsonl",
                "--baseline-name", "olmo_sft", "--tuned-name", "qwen_" + args.against,
                "--out", RUN / ("blind-olmo-vs-qwen-" + args.against))
            return
        if args.stage != "compare":
            check_gpu()
        if args.stage == "olmo":
            from mathwriting_rl.io import sha256_file

            if sha256_file(args.adapter / "adapter_model.safetensors") != OLMO_ADAPTER_SHA256:
                raise ValueError("The adapter differs from the expanded OLMo SFT control.")
            predict(RUN / "olmo.jsonl", OLMO, args.adapter.resolve())
            return
        if args.stage == "gpu":
            for stage in ("smoke", "baseline", "train", "evaluate", "compare"):
                execute(stage)
        else:
            execute(args.stage)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
