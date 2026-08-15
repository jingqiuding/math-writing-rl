from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from .alignment import build_alignment_queue
from .annotations import adjudicate_labels, export_blinded_tasks
from .collector_adapter import write_resolved_collector_data
from .config import load_model_config, load_train_config, validate_model_stage
from .datasets import SplitConfig, build_training_datasets
from .evaluation import score_predictions
from .inference import edit_jsonl
from .train import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="math-writing-rl",
        description="Constrained post-training for mathematical-writing editors.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check local data/training prerequisites")

    ingest = commands.add_parser("ingest-openreview", help="verify collector schema-v1 artifacts")
    ingest.add_argument("--collector-run", type=Path, required=True)
    ingest.add_argument("--out", type=Path, required=True)
    ingest.add_argument("--allowed-license", action="append", required=True)
    ingest.add_argument("--artifact-field", default="pdf")
    ingest.add_argument("--allow-authenticated-source", action="store_true")
    ingest.add_argument("--allow-without-writing-signal", action="store_true")

    align = commands.add_parser("align-openreview", help="extract and align PDF passages")
    align.add_argument("--resolved", type=Path, required=True)
    align.add_argument("--out", type=Path, required=True)
    align.add_argument("--minimum-similarity", type=float, default=0.45)

    export = commands.add_parser("export-annotations", help="create chronology-blinded A/B tasks")
    export.add_argument("--aligned", type=Path, required=True)
    export.add_argument("--tasks", type=Path, required=True)
    export.add_argument("--private-key", type=Path, required=True)
    export.add_argument("--seed", required=True)

    adjudicate = commands.add_parser("adjudicate", help="resolve blinded annotation votes")
    adjudicate.add_argument("--labels", type=Path, required=True)
    adjudicate.add_argument("--private-key", type=Path, required=True)
    adjudicate.add_argument("--out", type=Path, required=True)
    adjudicate.add_argument("--minimum-agreement", type=int, default=2)

    build = commands.add_parser("build-datasets", help="build SFT/DPO/RM/GRPO JSONL datasets")
    build.add_argument("--annotations", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--split-seed", default="math-writing-v1")
    build.add_argument("--train-fraction", type=float, default=0.90)
    build.add_argument("--validation-fraction", type=float, default=0.05)
    build.add_argument("--test-fraction", type=float, default=0.05)
    build.add_argument("--exclude-copy-sft", action="store_true")

    validate = commands.add_parser("validate-config", help="validate model and training JSON")
    validate.add_argument("--model-config", type=Path, required=True)
    validate.add_argument("--train-config", type=Path, required=True)

    train = commands.add_parser("train", help="run the stage named by a training config")
    train.add_argument("--model-config", type=Path, required=True)
    train.add_argument("--train-config", type=Path, required=True)

    infer = commands.add_parser("infer", help="edit drafts with hard-gated original fallback")
    infer.add_argument("--model-config", type=Path, required=True)
    infer.add_argument("--adapter")
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--out", type=Path, required=True)
    infer.add_argument("--reward-config", type=Path)
    infer.add_argument("--candidates", type=int, default=4)
    infer.add_argument("--maximum-new-tokens", type=int, default=512)
    infer.add_argument("--temperature", type=float, default=0.7)
    infer.add_argument("--minimum-style-margin", type=float, default=0.02)
    infer.add_argument("--load-in-4bit", action="store_true")

    evaluate = commands.add_parser("evaluate", help="score saved inference predictions")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    return parser


def doctor() -> dict[str, object]:
    packages = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate")
    }
    cuda: bool | None = None
    if packages["torch"]:
        import torch

        cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "pdftotext": shutil.which("pdftotext"),
        "packages": packages,
        "cuda_available": cuda,
        "core_data_pipeline_ready": bool(shutil.which("pdftotext")),
        "training_stack_ready": all(packages.values()),
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "doctor":
            result = doctor()
        elif args.command == "ingest-openreview":
            result = write_resolved_collector_data(
                args.collector_run,
                args.out,
                allowed_licenses=args.allowed_license,
                artifact_field=args.artifact_field,
                require_public=not args.allow_authenticated_source,
                require_writing_signal=not args.allow_without_writing_signal,
            )
        elif args.command == "align-openreview":
            result = build_alignment_queue(
                args.resolved,
                args.out,
                minimum_similarity=args.minimum_similarity,
            )
        elif args.command == "export-annotations":
            result = export_blinded_tasks(
                args.aligned, args.tasks, args.private_key, seed=args.seed
            )
        elif args.command == "adjudicate":
            result = adjudicate_labels(
                args.labels,
                args.private_key,
                args.out,
                minimum_agreement=args.minimum_agreement,
            )
        elif args.command == "build-datasets":
            result = build_training_datasets(
                args.annotations,
                args.out,
                split_config=SplitConfig(
                    train=args.train_fraction,
                    validation=args.validation_fraction,
                    test=args.test_fraction,
                    seed=args.split_seed,
                ),
                include_copy_sft=not args.exclude_copy_sft,
            )
        elif args.command == "validate-config":
            model = load_model_config(args.model_config)
            train = load_train_config(args.train_config)
            validate_model_stage(model, train.stage)
            result = {"valid": True, "model": model.name, "stage": train.stage}
        elif args.command == "train":
            result = run_training(args.model_config, args.train_config)
        elif args.command == "infer":
            result = edit_jsonl(
                model_config_path=args.model_config,
                adapter_path=args.adapter,
                input_path=args.input,
                output_path=args.out,
                reward_config_path=args.reward_config,
                candidates=args.candidates,
                maximum_new_tokens=args.maximum_new_tokens,
                temperature=args.temperature,
                minimum_style_margin=args.minimum_style_margin,
                load_in_4bit=args.load_in_4bit,
            )
        else:
            result = score_predictions(args.predictions, args.out)
        print(json.dumps(result, indent=2, sort_keys=True))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
