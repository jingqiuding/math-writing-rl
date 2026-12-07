import io
import json
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from mathwriting_rl import review_evidence as evidence


class LiteratureSearchTests(unittest.TestCase):
    def test_query_is_explicit_and_only_verified_doi_metadata_is_returned(self):
        items = [
            {"DOI": "https://invalid.example/anything", "title": ["Invalid record"]},
            {"DOI": "10.1234/test(#2)", "URL": "https://invalid.example/redirect",
             "title": ["A <i>short</i> result"], "author": [{"given": "Ada", "family": "Lovelace"}],
             "published": {"date-parts": [[2020, 1]]}},
            {"DOI": "10.1234/TEST(#2)", "title": ["Duplicate"]},
            {"DOI": "10.1234/unknown", "title": ["No author or date"]},
        ]
        raw = io.BytesIO(json.dumps({"message": {"items": items}}).encode())
        terms = "graph + matching & approximation"
        with patch.object(evidence, "urlopen", return_value=raw) as fetch:
            sources = evidence.search_literature(terms)
        url = urlsplit(fetch.call_args.args[0].full_url)
        self.assertEqual((url.scheme, url.netloc, url.path), ("https", "api.crossref.org", "/works"))
        self.assertEqual(parse_qs(url.query)["query.bibliographic"], [terms])
        self.assertEqual(sources, [
            {"id": "R1", "title": "A short result", "authors": "Ada Lovelace", "year": 2020,
             "doi": "10.1234/test(#2)", "url": "https://doi.org/10.1234/test%28%232%29"},
            {"id": "R2", "title": "No author or date", "authors": "", "year": None,
             "doi": "10.1234/unknown", "url": "https://doi.org/10.1234/unknown"},
        ])

    def test_blank_or_long_query_never_reaches_crossref(self):
        with patch.object(evidence, "urlopen") as fetch:
            self.assertEqual(evidence.search_literature("   "), [])
            with self.assertRaises(ValueError):
                evidence.search_literature("x" * 241)
            fetch.assert_not_called()

    def test_errors_do_not_turn_into_empty_results(self):
        for raw in (b"not json", b'{"message": {}}', b"x" * (evidence.MAX_BYTES + 1)):
            with self.subTest(prefix=raw[:10]), patch.object(evidence, "urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises(RuntimeError):
                    evidence.search_literature("matchings")
        with patch.object(evidence, "urlopen", side_effect=TimeoutError):
            with self.assertRaisesRegex(RuntimeError, "Crossref"):
                evidence.search_literature("matchings")

    def test_worked_example_has_three_distinct_anchored_findings_and_a_known_source(self):
        with patch.object(evidence, "urlopen") as fetch:
            sample = evidence.worked_example()
            fetch.assert_not_called()
        findings = {item["kind"]: item for item in sample["findings"]}
        self.assertEqual(set(findings), {"reasoning", "literature", "simplification"})
        for finding in findings.values():
            self.assertEqual(sample["text"].count(finding["quote"]), 1)
        self.assertEqual(findings["literature"]["source"]["url"], "https://doi.org/10.1073/pnas.43.9.842")
        self.assertIn("1–2–3–4", findings["reasoning"]["explanation"])
        self.assertIn("maximality", findings["simplification"]["next_step"])
