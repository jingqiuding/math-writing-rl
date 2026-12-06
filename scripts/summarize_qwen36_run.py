"""Summarize the base/SFT experiment on the frozen paper cohort and plot its loss."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def summarize_edits(path, official):
    if hashlib.sha256(path.read_bytes()).hexdigest() != official["predictions_sha256"]:
        raise ValueError(f"Prediction checksum differs from blind metrics: {path}")
    proposals = {}
    gate_failures = Counter()
    reason_counts = Counter()
    delivered_copy = 0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        if key in proposals:
            raise ValueError(f"Duplicate paper ID: {key}")
        anchor, raw = row["candidates"]
        if anchor["masked"] != row["source_masked"] or not anchor["is_copy"]:
            raise ValueError(f"First candidate is not the draft on {key}")
        proposals[key] = (row["draft"], raw["masked"])
        gate = raw["details"]
        if gate.get("fidelity_passed") is False:
            gate_failures[key] += 1
            reason_counts.update({s.split(":", 1)[0] for s in gate["fidelity_reasons"]})
        delivered_copy += row["selected"] == row["draft"]
    n = len(proposals)
    if n != official["papers"] or sum(official["outcomes"].values()) != n:
        raise ValueError(f"Paper counts differ from blind metrics: {path}")
    return {
        "papers": n,
        "raw_generation_outcomes": official["outcomes"],
        "deterministic_check_failures": official["deterministic_check_failures"],
        "selector_delivered_original": delivered_copy,
        "generation_gate_failed_papers": len(gate_failures),
        "gate_failure_reasons_by_paper": dict(sorted(reason_counts.items())),
    }, proposals


def make_curve(history, end, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = [(int(r["step"]), float(r["loss"])) for r in history if "loss" in r]
    val = [(int(r["step"]), float(r["eval_loss"])) for r in history if "eval_loss" in r]
    if not train or not val or val[0][0] != 0 or val[-1][0] != end:
        raise ValueError("The completed run must include training logs and both validation endpoints.")
    if not all(math.isfinite(value) for _, value in train + val):
        raise ValueError("Found a nonfinite loss.")
    steps, losses = zip(*train)
    fig, ax = plt.subplots(figsize=(8.4, 4.7), layout="constrained")
    ax.plot(steps, losses, linewidth=1.05, color="#95b4c6", label="Training per update")
    if len(train) >= 10:
        rolling = [mean(losses[i-9:i+1]) for i in range(9, len(losses))]
        ax.plot(steps[9:], rolling, linewidth=1.8, color="#176379", label="10-update mean")
    ax.scatter(*zip(*val), marker="D", s=50, color="#b43d26", zorder=3, label="Validation")
    for (step, loss), side in [(val[0], "left"), (val[-1], "right")]:
        ax.annotate(f"{loss:.3f}", (step, loss), xytext=(4 if side == "left" else -4, 9),
                    textcoords="offset points", ha=side, fontsize=9, color="#853620")
    ax.set(xlabel="Optimizer update", ylabel="Completion cross-entropy (nats/token)")
    ax.set_title("Qwen3.6-27B  |  TCS revision loss", loc="left", weight="bold", fontsize=14)
    ax.grid(axis="y", alpha=0.24)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.04, y=0.17)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)
    fig.savefig(target, dpi=175, facecolor="white")
    plt.close(fig)


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    state = read(root / "sft/checkpoints/trainer_state.json")
    training = read(root / "sft/train_metrics.json")
    official = read(root / "blind/metrics.json")
    base, original = summarize_edits(root / "base.jsonl", official["base"])
    sft, edited = summarize_edits(root / "tuned.jsonl", official["sft"])
    if original.keys() != edited.keys() or any(original[i][0] != edited[i][0] for i in original):
        raise ValueError("Base and SFT generations use different paper IDs or drafts.")
    history = state["log_history"]
    evals = [{k: row[k] for k in ("step", "eval_loss", "eval_mean_token_accuracy") if k in row}
             for row in history if "eval_loss" in row]
    make_curve(history, state["global_step"], output / "loss-curve.png")
    before, after = (float(row["eval_loss"]) for row in (evals[0], evals[-1]))
    summary = {
        "checkpoint": "Qwen/Qwen3.6-27B",
        "training": {k: training[k] for k in ("epoch", "train_loss", "train_runtime",
                     "train_examples", "eval_examples", "train_steps_per_second") if k in training},
        "optimizer_updates": state["global_step"],
        "reference_completion_validation": {
            "measured_points": evals, "loss_delta_end_minus_start": after-before,
            "relative_loss_reduction_percent": 100*(before-after)/before if before else None,
        },
        "actual_generation": {
            "base": base, "sft": sft, "matched_papers": len(original),
            "identical_raw_generations": sum(original[i][1] == edited[i][1] for i in original),
            "restored_identical_pairs": official["identical_outputs"],
            "cohort_sha256": official["cohort_sha256"],
        },
        "interpretation": "Validation loss measures prediction of author revisions. Raw generation "
                          "counts and deterministic checks describe model behavior. Establishing "
                          "readability improvement requires independent reader judgments.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed Qwen run directory")
    parser.add_argument("--out-dir", type=Path, help="destination for summary.json and loss-curve.png")
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.out_dir or args.run), indent=2))
