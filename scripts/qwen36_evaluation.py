"""Prepare the frozen TCS cohort and compare one free generation per model and paper."""

from __future__ import annotations

import argparse
import json
import secrets
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from mathwriting_rl.evaluation import export_editor_comparison
from mathwriting_rl.fidelity import validate_masked_edit
from mathwriting_rl.io import (
    atomic_write_bytes, atomic_write_json, atomic_write_jsonl, canonical_json_bytes,
    read_jsonl, sha256_bytes, sha256_file,
)
from mathwriting_rl.protection import PLACEHOLDER_RE, ProtectionError, protect_latex, restore_latex
from mathwriting_rl.rewards import NEEDS_REVIEW


COHORT_SHA256 = "5839bffe11cdee18ccb09cfbb3692419b9f506b0b38d66fd5c302c9c67348342"
COHORT_SIZE = 35


def indexed(path: Path) -> dict[str, dict]:
    result = {}
    for row in read_jsonl(path):
        key = row.get("id")
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"{path}: missing or duplicate ID")
        result[key] = row
    return result


def cohort(path: Path) -> dict[str, dict]:
    if sha256_file(path) != COHORT_SHA256:
        raise ValueError(f"{path}: does not match the pre-registered cohort SHA-256")
    rows = indexed(path)
    if len(rows) != COHORT_SIZE or len({row["group_id"] for row in rows.values()}) != COHORT_SIZE:
        raise ValueError("expected one input from each of 35 held-out papers")
    for key, row in rows.items():
        source = protect_latex(row["draft"])
        if (row["review_required"] is not False or row["source_masked"] != source.masked
                or row["expected_placeholders"] != list(source.placeholders)):
            raise ValueError(f"{key}: source is inconsistent with the frozen protection contract")
    return rows


def prepare(inputs: Path, out: Path) -> dict:
    rows = cohort(inputs)
    if out.exists() and sha256_file(out) != COHORT_SHA256:
        raise FileExistsError(f"refusing to overwrite a different cohort: {out}")
    if not out.exists():
        atomic_write_bytes(out, inputs.read_bytes())
    return {"papers": len(rows), "sha256": COHORT_SHA256, "file": str(out)}


def raw_edits(path: Path, expected: dict[str, dict]) -> tuple[list[dict], dict]:
    predictions = indexed(path)
    if predictions.keys() != expected.keys():
        raise ValueError(f"{path}: predictions must cover the exact frozen cohort")
    edits = []
    outcomes = Counter()
    failures = 0
    for key, sample in expected.items():
        row = predictions[key]
        if any(row.get(f) != sample[f] for f in ("draft", "source_masked", "expected_placeholders")):
            raise ValueError(f"{key}: prediction has a different source")
        candidates = row.get("candidates", [])
        # For review_required=False infer prepends exactly one synthetic copy.
        # The subsequent single element is the actual greedy model completion.
        if (row.get("used_safety_abstention") or len(candidates) != 2
                or candidates[0].get("is_copy") is not True
                or candidates[0].get("masked") != sample["source_masked"]):
            raise ValueError(f"{key}: expected a copy anchor followed by one generated candidate")
        raw = candidates[1].get("masked")
        if not isinstance(raw, str):
            raise ValueError(f"{key}: missing raw model text")
        protected = protect_latex(sample["draft"])
        fidelity = validate_masked_edit(protected.masked, raw, protected.placeholders)
        failures += int(not fidelity.passed)
        text = raw
        if not raw:
            outcome = "empty"
        elif raw == NEEDS_REVIEW:
            outcome = "abstained"
        else:
            try:
                text = restore_latex(raw, protected.spans)
            except ProtectionError:
                # Display the generated words, retaining omissions, repetitions, order
                # and unknown placeholders. The stored prediction preserves the raw mask.
                mapping = {span.placeholder: span.raw for span in protected.spans}
                text = PLACEHOLDER_RE.sub(lambda m: mapping.get(m[0], m[0]), raw)
                outcome = "invalid_placeholders"
            else:
                if text == sample["draft"]:
                    outcome = "exact_copy"
                elif text.split() == sample["draft"].split():
                    outcome = "whitespace_only"
                else:
                    outcome = "changed"
        outcomes[outcome] += 1
        # The reusable blinder expects a field named selected. Here it means the
        # raw model output even when infer's safety/style selector delivered a copy.
        edits.append({"id": key, "draft": sample["draft"], "selected": text})
    return edits, {"papers": len(edits), "outcomes": dict(outcomes),
                   "deterministic_check_failures": failures, "predictions_sha256": sha256_file(path)}


def content_hash(row: dict) -> str:
    return sha256_bytes(canonical_json_bytes({k: row[k] for k in ("id", "draft", "A", "B")}))


def validate_names(left: str, right: str) -> None:
    reserved = {"tie", "uncertain", "cohort_sha256", "pairs", "identical_outputs"}
    if left == right or any(not isinstance(n, str) or not n.strip() or n in reserved
                            for n in (left, right)):
        raise ValueError("use distinct nonempty model names that do not collide with metric fields")


def compare(inputs: Path, baseline: Path, tuned: Path, out: Path,
            baseline_name: str = "base", tuned_name: str = "sft") -> dict:
    validate_names(baseline_name, tuned_name)
    expected = cohort(inputs)
    if out.exists():
        raise FileExistsError(f"choose a new comparison directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        stats = {"cohort_sha256": COHORT_SHA256}
        names = {"base": baseline_name, "sft": tuned_name}
        for role, path in (("base", baseline), ("sft", tuned)):
            edits, stats[names[role]] = raw_edits(path, expected)
            atomic_write_jsonl(stage / f"{role}.jsonl", edits)
        packet = stage / "blind"
        stats.update(export_editor_comparison(
            stage / "base.jsonl", stage / "sft.jsonl", packet, secrets.token_hex(32)
        ))
        tasks = indexed(packet / "review.jsonl")
        keys = list(read_jsonl(packet / "private-key.jsonl"))
        for key in keys:
            for side in ("A", "B"):
                key[side] = names[key[side]]
            key["content_sha256"] = content_hash(tasks[key["id"]])
        atomic_write_jsonl(packet / "private-key.jsonl", keys)
        atomic_write_json(packet / "metrics.json", stats)
        packet.rename(out)
    return stats


def score(review: Path, key: Path, out: Path) -> dict:
    tasks, keys = indexed(review), indexed(key)
    if not tasks or tasks.keys() != keys.keys():
        raise ValueError("completed review and key must contain the same IDs")
    first = next(iter(keys.values()))
    validate_names(first.get("A"), first.get("B"))
    fidelity = {name: Counter() for name in sorted((first["A"], first["B"]))}
    preference = Counter()
    for item, task in tasks.items():
        mapping = keys[item]
        if {mapping.get("A"), mapping.get("B")} != set(fidelity):
            raise ValueError(f"{item}: invalid comparison key")
        if mapping["content_sha256"] != content_hash(task):
            raise ValueError(f"{item}: review texts differ from the blinded originals")
        for side in ("A", "B"):
            label = task[f"{side}_preserves_math"]
            # A missing model answer or an explicit abstention is observable without
            # a mathematical verdict. A reviewer can also flag truncated prose.
            evident = {"": "incomplete", NEEDS_REVIEW: "abstained"}.get(task[side])
            if evident:
                if label is not None and label != evident:
                    raise ValueError(f"{item}: {side} returned an {evident} response")
                outcome = evident
            elif type(label) is bool:
                outcome = "preserves_math" if label else "changes_math"
            elif label in ("uncertain", "incomplete", "abstained"):
                outcome = label
            else:
                raise ValueError(f"{item}: rate {side}_preserves_math as true, false, uncertain, "
                                 "incomplete or abstained")
            fidelity[mapping[side]][outcome] += 1
        label = task.get("writing_preference")
        if task["A_preserves_math"] is True and task["B_preserves_math"] is True:
            if label not in ("A", "B", "tie", "uncertain"):
                raise ValueError(f"{item}: supply a writing preference on the jointly faithful pair")
            preference[mapping.get(label, label)] += 1
        elif label is not None:
            raise ValueError(f"{item}: leave preference null when fidelity is false or uncertain")
    result = {
        "papers": len(tasks),
        "math_fidelity_by_model": {name: dict(counts) for name, counts in fidelity.items()},
        "jointly_faithful_papers": sum(preference.values()),
        "writing_preference_on_jointly_faithful_pairs": dict(preference),
    }
    if out.resolve() in {review.resolve(), key.resolve()}:
        raise ValueError("summary must use a separate output file")
    atomic_write_json(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("prepare", help="copy and verify the registered 35-paper input")
    paired = commands.add_parser("compare", help="export raw base and SFT outputs for blind review")
    for sub in (freeze, paired):
        sub.add_argument("--inputs", required=True, type=Path)
    paired.add_argument("--baseline", required=True, type=Path)
    paired.add_argument("--tuned", required=True, type=Path)
    paired.add_argument("--baseline-name", default="base", help="private label for --baseline")
    paired.add_argument("--tuned-name", default="sft", help="private label for --tuned")
    grade = commands.add_parser("score", help="summarize a completed human review")
    grade.add_argument("--review", required=True, type=Path)
    grade.add_argument("--key", required=True, type=Path)
    for sub in (freeze, paired, grade):
        sub.add_argument("--out", required=True, type=Path)
    args = vars(parser.parse_args())
    method = {"prepare": prepare, "compare": compare, "score": score}[args.pop("command")]
    print(json.dumps(method(**args), indent=2))


if __name__ == "__main__":
    main()
