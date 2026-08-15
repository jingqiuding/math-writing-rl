from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mathwriting_rl.collector_adapter import resolve_collector_run
from mathwriting_rl.io import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    read_jsonl,
    sha256_bytes,
)


def make_collector_run(root: Path) -> None:
    before = b"%PDF-1.7\nbefore"
    after = b"%PDF-1.7\nafter"
    before_hash = sha256_bytes(before)
    after_hash = sha256_bytes(after)
    before_rel = Path("blobs") / "sha256" / before_hash[:2] / f"{before_hash}.pdf"
    after_rel = Path("blobs") / "sha256" / after_hash[:2] / f"{after_hash}.pdf"
    atomic_write_bytes(root / before_rel, before)
    atomic_write_bytes(root / after_rel, after)
    atomic_write_json(root / "manifest.json", {"schema_version": 1})
    artifacts = [
        {
            "artifact_id": "a1",
            "paper_id": "p1",
            "status": "downloaded",
            "field": "pdf",
            "source_edit_id": "e1",
            "source_value": "/pdf/v1",
            "license": "CC BY 4.0",
            "blob_path": before_rel.as_posix(),
            "sha256": before_hash,
        },
        {
            "artifact_id": "a2",
            "paper_id": "p1",
            "status": "downloaded",
            "field": "pdf",
            "source_edit_id": "e2",
            "source_value": "/pdf/v2",
            "license": "CC BY 4.0",
            "blob_path": after_rel.as_posix(),
            "sha256": after_hash,
        },
    ]
    paper = {
        "schema_version": 1,
        "paper_id": "p1",
        "forum": "p1",
        "venue_id": "Test/2026",
        "public_only_collection": True,
        "versions": [
            {
                "index": 0,
                "edit_id": "e1",
                "license": "CC BY 4.0",
                "artifact_values": {"pdf": "/pdf/v1"},
                "artifact_ids": {"pdf": "a1"},
                "destructively_modified_edit": False,
            },
            {
                "index": 1,
                "edit_id": "e2",
                "license": "CC BY 4.0",
                "artifact_values": {"pdf": "/pdf/v2"},
                "artifact_ids": {"pdf": "a2"},
                "destructively_modified_edit": False,
            },
        ],
        "replay_validation": {"status": "matched", "mismatched_content_fields": []},
        "artifacts": artifacts,
        "replies": [
            {
                "id": "r1",
                "content": {"comment": {"value": "The exposition is unclear."}},
                "collection_signals": {
                    "kind": "official_review",
                    "writing_feedback": True,
                    "writing_feedback_matches": ["exposition"],
                },
            }
        ],
    }
    atomic_write_jsonl(root / "papers.jsonl", [paper])
    pair = {
        "candidate_id": "p1:0",
        "paper_id": "p1",
        "forum": "p1",
        "venue_id": "Test/2026",
        "before_snapshot_index": 0,
        "after_snapshot_index": 1,
        "before_edit_id": "e1",
        "after_edit_id": "e2",
        "before_artifacts": {"pdf": "/pdf/v1"},
        "after_artifacts": {"pdf": "/pdf/v2"},
        "changed_artifact_fields": ["pdf"],
        "intervening_reply_ids": ["r1"],
        "writing_signal_reply_ids": ["r1"],
        "automatic_flags": [],
        "mining_tier": "bronze",
        "reward_label_eligible": False,
    }
    atomic_write_jsonl(root / "candidate_pairs.jsonl", [pair])


class CollectorAdapterTests(unittest.TestCase):
    def test_resolves_verified_version_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_collector_run(root)
            accepted, rejected = resolve_collector_run(
                root, allowed_licenses=["CC BY 4.0"]
            )
            self.assertEqual(len(accepted), 1)
            self.assertFalse(rejected)
            self.assertEqual(accepted[0]["before"]["artifact_id"], "a1")
            self.assertEqual(accepted[0]["review_evidence"][0]["reply_id"], "r1")

    def test_hash_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_collector_run(root)
            paper = next(read_jsonl(root / "papers.jsonl"))
            blob = root / paper["artifacts"][0]["blob_path"]
            atomic_write_bytes(blob, b"tampered")
            accepted, rejected = resolve_collector_run(
                root, allowed_licenses=["CC BY 4.0"]
            )
            self.assertFalse(accepted)
            self.assertIn("hash mismatch", rejected[0]["reason"])

    def test_writing_signal_must_resolve_to_verified_reply(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_collector_run(root)
            pair = next(read_jsonl(root / "candidate_pairs.jsonl"))
            pair["writing_signal_reply_ids"] = ["missing"]
            pair["intervening_reply_ids"] = ["missing"]
            atomic_write_jsonl(root / "candidate_pairs.jsonl", [pair])
            accepted, rejected = resolve_collector_run(
                root, allowed_licenses=["CC BY 4.0"]
            )
            self.assertFalse(accepted)
            self.assertIn("reply missing is missing", rejected[0]["reason"])

    def test_artifact_metadata_and_blob_path_are_revalidated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_collector_run(root)
            paper = next(read_jsonl(root / "papers.jsonl"))
            paper["artifacts"][0]["field"] = "supplementary_material"
            atomic_write_jsonl(root / "papers.jsonl", [paper])
            accepted, rejected = resolve_collector_run(
                root, allowed_licenses=["CC BY 4.0"]
            )
            self.assertFalse(accepted)
            self.assertIn("field mismatch", rejected[0]["reason"])

    def test_inherited_artifact_source_edit_is_validated_against_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_collector_run(root)
            paper = next(read_jsonl(root / "papers.jsonl"))
            after_version = paper["versions"][1]
            after_version["index"] = 2
            paper["versions"].insert(
                1,
                {
                    "index": 1,
                    "edit_id": "metadata-edit",
                    "license": "CC BY 4.0",
                    "artifact_values": {"pdf": "/pdf/v1"},
                    "artifact_ids": {"pdf": "a1"},
                    "destructively_modified_edit": False,
                },
            )
            atomic_write_jsonl(root / "papers.jsonl", [paper])
            pair = next(read_jsonl(root / "candidate_pairs.jsonl"))
            pair["before_snapshot_index"] = 1
            pair["after_snapshot_index"] = 2
            pair["before_edit_id"] = "metadata-edit"
            atomic_write_jsonl(root / "candidate_pairs.jsonl", [pair])
            accepted, rejected = resolve_collector_run(
                root, allowed_licenses=["CC BY 4.0"]
            )
            self.assertEqual(len(accepted), 1)
            self.assertFalse(rejected)

    def test_authenticated_collection_requires_explicit_public_readers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_collector_run(root)
            paper = next(read_jsonl(root / "papers.jsonl"))
            paper["public_only_collection"] = False
            for version in paper["versions"]:
                version["note"] = {"readers": ["everyone"]}
            paper["replies"][0]["readers"] = ["everyone"]
            atomic_write_jsonl(root / "papers.jsonl", [paper])
            accepted, rejected = resolve_collector_run(
                root, allowed_licenses=["CC BY 4.0"]
            )
            self.assertEqual(len(accepted), 1)
            self.assertFalse(rejected)

            paper["replies"][0]["readers"] = ["Test/Reviewers"]
            atomic_write_jsonl(root / "papers.jsonl", [paper])
            accepted, rejected = resolve_collector_run(
                root, allowed_licenses=["CC BY 4.0"]
            )
            self.assertFalse(accepted)
            self.assertIn("not explicitly public", rejected[0]["reason"])


if __name__ == "__main__":
    unittest.main()
