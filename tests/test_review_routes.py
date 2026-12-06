import json
from http.client import HTTPConnection
from threading import Thread
from unittest import TestCase
from unittest.mock import Mock, patch

from mathwriting_rl.polish_app import PolishServer


class ReviewRouteTests(TestCase):
    def setUp(self):
        self.reviewer = Mock()
        self.reviewer.status.return_value = {
            "ready": True, "model": "test-reviewer", "host": "localhost", "detail": "Ready"
        }
        self.reviewer.review.return_value = {"findings": []}
        self.server = PolishServer(0, Mock(), reviewer=self.reviewer)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, **headers):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        self.addCleanup(conn.close)
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, json.dumps(body) if body is not None else None, headers)
        response = conn.getresponse()
        return response.status, response.read()

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_only_author_search_terms_go_to_crossref(self, search):
        source = {"id": "R1", "title": "Example paper"}
        search.return_value = [source]
        passage = {"text": "Private conjecture.", "bibliography": "Author-supplied references.",
                   "query": "matching Berge"}
        code, data = self.request("POST", "/api/review", passage)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(data)["source_count"], 1)
        search.assert_called_once_with("matching Berge")
        self.reviewer.review.assert_called_once_with(passage["text"], passage["bibliography"], [source])

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_example_and_blank_query_make_no_lookup(self, search):
        code, data = self.request("GET", "/api/review/example")
        self.assertEqual(code, 200)
        example = json.loads(data)
        self.assertEqual({f["kind"] for f in example["findings"]},
                         {"reasoning", "literature", "simplification"})
        self.reviewer.review.assert_not_called()
        code, _ = self.request("POST", "/api/review", {"text": "Claim."})
        self.assertEqual(code, 200)
        self.reviewer.review.assert_called_once_with("Claim.", "", [])
        search.assert_not_called()

    @patch("mathwriting_rl.polish_app.search_literature", side_effect=RuntimeError("service unavailable"))
    def test_a_lookup_failure_leaves_the_rest_of_the_review_available(self, search):
        code, body = self.request("POST", "/api/review", {"text": "Claim.", "query": "topic"})
        result = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(result["source_count"], 0)
        self.assertTrue(result["literature_warning"])
        self.reviewer.review.assert_called_once_with("Claim.", "", [])

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_rejects_invalid_busy_and_unconfigured_requests_before_search(self, search):
        for field, value, status in (("query", 123, 400), ("bibliography", "\udfff", 400),
                                     ("text", "x" * 24001, 413), ("query", "x" * 241, 413)):
            self.assertEqual(self.request("POST", "/api/review",
                                         {"text": "Claim.", field: value})[0], status)
        with self.server.review_lock:
            self.assertEqual(self.request("POST", "/api/review", {"text": "Claim.", "query": "q"})[0], 409)
        self.reviewer.status.return_value = {"ready": False, "detail": "Set a model."}
        self.assertEqual(self.request("POST", "/api/review", {"text": "Claim.", "query": "q"})[0], 503)
        self.assertEqual(self.request("POST", "/api/review", {"text": "Claim."},
                                      Origin="https://example.org")[0], 403)
        search.assert_not_called()
        self.reviewer.review.assert_not_called()
