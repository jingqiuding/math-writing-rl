from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .io import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl, sha256_file


COLLECTOR_SCHEMA_VERSION = 1


class CollectorDataError(ValueError):
    pass


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _license_key(value: str) -> str:
    return " ".join(value.casefold().split())


def _string_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise CollectorDataError(f"{name} must be a list of strings")
    result = list(value)
    if any(not isinstance(item, str) or not item for item in result):
        raise CollectorDataError(f"{name} must be a list of nonempty strings")
    if len(result) != len(set(result)):
        raise CollectorDataError(f"{name} contains duplicates")
    return result


def _content_text(reply: Mapping[str, Any]) -> str:
    content = reply.get("content")
    if not isinstance(content, Mapping):
        return ""
    pieces: list[str] = []
    for entry in content.values():
        if isinstance(entry, Mapping):
            entry = entry.get("value")
        if isinstance(entry, str):
            pieces.append(entry)
        elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
            pieces.extend(value for value in entry if isinstance(value, str))
    return "\n".join(pieces)


def _explicitly_public(record: Any) -> bool:
    if not isinstance(record, Mapping):
        return False
    readers = record.get("readers")
    return (
        isinstance(readers, Sequence)
        and not isinstance(readers, (str, bytes))
        and "everyone" in readers
    )


def _artifact_by_id(paper: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    artifacts = paper.get("artifacts")
    if not isinstance(artifacts, Sequence):
        raise CollectorDataError("paper has no artifact list")
    result: dict[str, Mapping[str, Any]] = {}
    for artifact in artifacts:
        if not isinstance(artifact, Mapping) or not isinstance(
            artifact.get("artifact_id"), str
        ):
            continue
        identifier = artifact["artifact_id"]
        if identifier in result:
            raise CollectorDataError(f"duplicate artifact id {identifier}")
        result[identifier] = artifact
    return result


def _resolve_artifact(
    *,
    run_root: Path,
    paper: Mapping[str, Any],
    pair: Mapping[str, Any],
    side: str,
    field: str,
    allowed_licenses: set[str],
) -> dict[str, Any]:
    versions = paper.get("versions")
    if not isinstance(versions, Sequence):
        raise CollectorDataError("paper has no versions")
    index_value = pair.get(f"{side}_snapshot_index")
    if not isinstance(index_value, int) or not 0 <= index_value < len(versions):
        raise CollectorDataError(f"invalid {side} snapshot index")
    version = versions[index_value]
    if not isinstance(version, Mapping):
        raise CollectorDataError(f"invalid {side} version record")
    if version.get("index") != index_value:
        raise CollectorDataError(f"{side} version index mismatch")
    if version.get("edit_id") != pair.get(f"{side}_edit_id"):
        raise CollectorDataError(f"{side} edit id mismatch")
    if version.get("destructively_modified_edit") is True:
        raise CollectorDataError(f"{side} version comes from a destructive edit")
    artifact_values = version.get("artifact_values")
    pair_artifacts = pair.get(f"{side}_artifacts")
    if not isinstance(artifact_values, Mapping) or not isinstance(
        pair_artifacts, Mapping
    ):
        raise CollectorDataError(f"{side} artifact values are missing")
    if artifact_values.get(field) != pair_artifacts.get(field):
        raise CollectorDataError(f"{side} artifact value mismatch")
    artifact_ids = version.get("artifact_ids")
    if not isinstance(artifact_ids, Mapping) or not isinstance(
        artifact_ids.get(field), str
    ):
        raise CollectorDataError(f"{side} version has no {field} artifact id")
    artifact = _artifact_by_id(paper).get(artifact_ids[field])
    if artifact is None:
        raise CollectorDataError(f"{side} artifact record is missing")
    if artifact.get("status") != "downloaded":
        raise CollectorDataError(f"{side} artifact is not downloaded")
    if artifact.get("paper_id") != pair.get("paper_id"):
        raise CollectorDataError(f"{side} artifact belongs to another paper")
    if artifact.get("field") != field:
        raise CollectorDataError(f"{side} artifact field mismatch")
    source_edit_id = artifact.get("source_edit_id")
    if source_edit_id is not None:
        if not isinstance(source_edit_id, str) or not any(
            isinstance(candidate_version, Mapping)
            and candidate_version.get("edit_id") == source_edit_id
            and isinstance(candidate_version.get("artifact_ids"), Mapping)
            and candidate_version["artifact_ids"].get(field) == artifact["artifact_id"]
            for candidate_version in versions[: index_value + 1]
        ):
            raise CollectorDataError(f"{side} artifact source edit is not in its history")
    if artifact.get("source_value") != pair_artifacts.get(field):
        raise CollectorDataError(f"{side} artifact source value mismatch")

    version_license = version.get("license")
    artifact_license = artifact.get("license")
    if not isinstance(version_license, str) or not isinstance(artifact_license, str):
        raise CollectorDataError(f"{side} artifact or version license is missing")
    if _license_key(version_license) != _license_key(artifact_license):
        raise CollectorDataError(f"{side} artifact/version licenses disagree")
    if _license_key(version_license) not in allowed_licenses:
        raise CollectorDataError(f"{side} license is not allowlisted")

    blob_path = artifact.get("blob_path")
    if not isinstance(blob_path, str):
        raise CollectorDataError(f"{side} artifact blob path is missing")
    blob_root = (run_root / "blobs").resolve()
    resolved = (run_root / blob_path).resolve()
    if not _under(resolved, blob_root):
        raise CollectorDataError(f"{side} blob path escapes the collector blob root")
    if not resolved.is_file():
        raise CollectorDataError(f"{side} blob does not exist")
    expected_hash = artifact.get("sha256")
    if not isinstance(expected_hash, str) or sha256_file(resolved) != expected_hash:
        raise CollectorDataError(f"{side} blob hash mismatch")
    return {
        "artifact_id": artifact["artifact_id"],
        "field": field,
        "path": str(resolved),
        "sha256": expected_hash,
        "license": version_license,
        "snapshot_index": index_value,
        "edit_id": version.get("edit_id"),
        "tcdate": version.get("tcdate"),
    }


def resolve_collector_run(
    run_dir: Path,
    *,
    allowed_licenses: Iterable[str],
    artifact_field: str = "pdf",
    require_public: bool = True,
    require_writing_signal: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    run_root = run_dir.resolve()
    manifest = read_json(run_root / "manifest.json")
    if manifest.get("schema_version") != COLLECTOR_SCHEMA_VERSION:
        raise CollectorDataError("unsupported collector manifest schema")
    papers: dict[str, dict[str, Any]] = {}
    for paper in read_jsonl(run_root / "papers.jsonl"):
        if paper.get("schema_version") != COLLECTOR_SCHEMA_VERSION:
            raise CollectorDataError("unsupported paper schema")
        paper_id = paper.get("paper_id")
        if not isinstance(paper_id, str):
            raise CollectorDataError("paper id is missing")
        if paper_id in papers:
            raise CollectorDataError(f"duplicate paper id {paper_id}")
        papers[paper_id] = paper

    allowed_values = list(allowed_licenses)
    if any(not isinstance(value, str) or not value.strip() for value in allowed_values):
        raise CollectorDataError("allowed licenses must be nonempty strings")
    allowed = {_license_key(value) for value in allowed_values}
    if not allowed:
        raise CollectorDataError("at least one exact allowed license is required")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_candidates: set[str] = set()
    for pair in read_jsonl(run_root / "candidate_pairs.jsonl"):
        candidate_id = pair.get("candidate_id")
        paper_id = pair.get("paper_id")
        try:
            if not isinstance(candidate_id, str) or not isinstance(paper_id, str):
                raise CollectorDataError("candidate or paper id is missing")
            if candidate_id in seen_candidates:
                raise CollectorDataError("duplicate candidate id")
            seen_candidates.add(candidate_id)
            paper = papers.get(paper_id)
            if paper is None:
                raise CollectorDataError("paper record is missing")
            if pair.get("venue_id") != paper.get("venue_id"):
                raise CollectorDataError("paper/venue mismatch")
            if pair.get("forum") != paper.get("forum"):
                raise CollectorDataError("paper/forum mismatch")
            if pair.get("mining_tier") != "bronze":
                raise CollectorDataError("collector candidate must have bronze mining tier")
            if pair.get("reward_label_eligible") is not False:
                raise CollectorDataError("collector candidate must remain bronze/unlabeled")
            authenticated_collection = paper.get("public_only_collection") is not True
            replay = paper.get("replay_validation")
            if not isinstance(replay, Mapping) or replay.get("status") != "matched":
                raise CollectorDataError("paper edit replay was not validated")
            flags = _string_list(pair.get("automatic_flags"), "automatic_flags")
            fatal_flags = {"replay_mismatch", "destructively_modified_edit"}
            if fatal_flags.intersection(flags):
                raise CollectorDataError("candidate has a fatal collector flag")
            writing_ids = _string_list(
                pair.get("writing_signal_reply_ids"), "writing_signal_reply_ids"
            )
            intervening_ids = _string_list(
                pair.get("intervening_reply_ids"), "intervening_reply_ids"
            )
            if require_writing_signal and not writing_ids:
                raise CollectorDataError("candidate has no writing-feedback signal")
            if not set(writing_ids).issubset(intervening_ids):
                raise CollectorDataError("writing-feedback replies are not intervening")
            changed = _string_list(
                pair.get("changed_artifact_fields"), "changed_artifact_fields"
            )
            if artifact_field not in changed:
                raise CollectorDataError(f"candidate does not change {artifact_field}")

            before = _resolve_artifact(
                run_root=run_root,
                paper=paper,
                pair=pair,
                side="before",
                field=artifact_field,
                allowed_licenses=allowed,
            )
            after = _resolve_artifact(
                run_root=run_root,
                paper=paper,
                pair=pair,
                side="after",
                field=artifact_field,
                allowed_licenses=allowed,
            )
            if require_public and authenticated_collection:
                versions = paper["versions"]
                for side, resolved_artifact in (("before", before), ("after", after)):
                    version = versions[resolved_artifact["snapshot_index"]]
                    if not _explicitly_public(version.get("note")):
                        raise CollectorDataError(
                            f"authenticated {side} version is not explicitly public"
                        )
            if before["artifact_id"] == after["artifact_id"] or before["sha256"] == after["sha256"]:
                raise CollectorDataError("candidate artifacts are not distinct")
            replies: dict[str, Mapping[str, Any]] = {}
            for reply in paper.get("replies", []):
                if not isinstance(reply, Mapping) or not isinstance(reply.get("id"), str):
                    continue
                reply_id = reply["id"]
                if reply_id in replies:
                    raise CollectorDataError(f"duplicate reply id {reply_id}")
                replies[reply_id] = reply
            evidence: list[dict[str, Any]] = []
            for reply_id in writing_ids:
                reply = replies.get(reply_id)
                if reply is None:
                    raise CollectorDataError(f"writing-feedback reply {reply_id} is missing")
                if require_public and authenticated_collection and not _explicitly_public(
                    reply
                ):
                    raise CollectorDataError(
                        f"authenticated writing-feedback reply {reply_id} is not explicitly public"
                    )
                signals = reply.get("collection_signals", {})
                if not isinstance(signals, Mapping) or signals.get("writing_feedback") is not True:
                    raise CollectorDataError(
                        f"reply {reply_id} is not marked as writing feedback"
                    )
                evidence.append(
                    {
                        "reply_id": reply_id,
                        "kind": signals.get("kind"),
                        "matches": copy.deepcopy(signals.get("writing_feedback_matches", [])),
                        "text": _content_text(reply),
                    }
                )
            accepted.append(
                {
                    "schema_version": 1,
                    "candidate_id": candidate_id,
                    "paper_id": paper_id,
                    "forum": pair.get("forum"),
                    "venue_id": pair.get("venue_id"),
                    "before": before,
                    "after": after,
                    "review_evidence": evidence,
                    "collector_flags": copy.deepcopy(flags),
                    "collector_run": str(run_root),
                    "collector_manifest_sha256": sha256_file(run_root / "manifest.json"),
                }
            )
        except (CollectorDataError, OSError) as exc:
            rejected.append(
                {
                    "candidate_id": candidate_id,
                    "paper_id": paper_id,
                    "reason": str(exc),
                }
            )
    return accepted, rejected


def write_resolved_collector_data(
    run_dir: Path,
    output_dir: Path,
    *,
    allowed_licenses: Iterable[str],
    artifact_field: str = "pdf",
    require_public: bool = True,
    require_writing_signal: bool = True,
) -> dict[str, Any]:
    accepted, rejected = resolve_collector_run(
        run_dir,
        allowed_licenses=allowed_licenses,
        artifact_field=artifact_field,
        require_public=require_public,
        require_writing_signal=require_writing_signal,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(output_dir / "resolved_pairs.jsonl", accepted)
    atomic_write_jsonl(output_dir / "rejected_pairs.jsonl", rejected)
    summary = {"accepted": len(accepted), "rejected": len(rejected)}
    atomic_write_json(output_dir / "ingest_summary.json", summary)
    return summary
