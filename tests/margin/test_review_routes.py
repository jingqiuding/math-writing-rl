import json
from http.client import HTTPConnection
from threading import Event, Thread
from unittest import TestCase
from unittest.mock import Mock, patch

from mathwriting_rl.manuscript_review import Reviewer
from mathwriting_rl.polish_app import PolishHandler, PolishServer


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

    def test_can_select_model_immediately_after_a_rejected_selection(self):
        finish_first_handler = Event()
        send_json = PolishHandler._json

        def send_then_wait(handler, status, payload):
            send_json(handler, status, payload)
            if status == 400:
                # The client has the response, but its server thread hasn't returned.
                finish_first_handler.wait(timeout=5)

        with patch.object(PolishHandler, "_json", send_then_wait):
            try:
                route = "/api/review/mode"
                self.assertEqual(self.request("POST", route, {"mode": "invalid"})[0], 400)
                self.assertEqual(self.request("POST", route, {"mode": "api_key"})[0], 200)
            finally:
                finish_first_handler.set()

    def test_save_model_id_replaces_reviewer_without_sending_passage_or_echoing_key(self):
        self.server.reviewer = Reviewer()
        route = "/api/review/settings"
        settings = {"model": "my-proof-reviewer", "base_url": "https://provider.example/v1",
                    "api_key": "test-only-credential"}
        status, body = self.request("POST", route, settings)
        self.assertEqual(status, 200)
        self.assertNotIn(b"test-only-credential", body)
        saved = json.loads(body)
        self.assertEqual(saved["model"], settings["model"])
        self.assertTrue(saved["ready"])
        self.assertTrue(saved["has_key"])
        self.assertEqual(saved, json.loads(self.request("GET", "/api/review/status")[1]))
        with self.server.review_lock:
            self.assertEqual(self.request("POST", route, settings)[0], 409)
        self.assertEqual(self.request("POST", route, settings, Origin="https://elsewhere.example")[0], 403)
        self.assertEqual(self.request("POST", route, {"model": 12})[0], 400)
        self.assertEqual(saved, self.server.review_status())
        code, body = self.request("POST", route, {"model": "my-proof-reviewer", "base_url": ""})
        self.assertEqual(code, 200)
        public = json.loads(body)
        self.assertEqual(public["base_url"], "https://api.openai.com/v1")
        self.assertFalse(public["has_key"])
        self.assertFalse(public["ready"])

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_stale_model_selection_never_sends_passage(self, search):
        status, _ = self.request("POST", "/api/review", {
            "text": "A claim.", "query": "graph", "target": {"model": "outdated", "base_url": ""}
        })
        self.assertEqual(status, 409)
        self.reviewer.review.assert_not_called()
        search.assert_not_called()

    def test_use_connected_plans_catalog_for_review_then_disconnect(self):
        self.server.chatgpt = auth = Mock()
        self.server.plan_reviewer = plan = Mock()
        auth.start.return_value = {"url": "https://auth.openai.com/oauth/authorize?test=1"}
        auth.status.return_value = {"connected": False, "connecting": False, "detail": "Connect"}
        plan.catalog.return_value = [{"slug": "plan-test", "display_name": "Plan test"}]
        code, body = self.request("POST", "/api/chatgpt/connect", {})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body), auth.start.return_value)
        self.assertEqual(json.loads(self.request("GET", "/api/chatgpt/status")[1])["mode"], "chatgpt")
        self.assertEqual(self.request("GET", "/api/chatgpt/models")[0], 400)
        auth.status.return_value["connected"] = True
        catalog = json.loads(self.request("GET", "/api/chatgpt/models")[1])
        self.assertEqual(catalog["models"], ["plan-test"])
        self.assertEqual(catalog["catalog"], plan.catalog.return_value)
        self.assertEqual(self.request("POST", "/api/review/mode", {"mode": "chatgpt", "model": "unlisted"})[0], 400)
        target = {"mode": "chatgpt", "model": "plan-test"}
        self.assertEqual(self.request("POST", "/api/review/mode", target)[0], 200)
        plan.review.return_value = {"findings": []}
        code, body = self.request("POST", "/api/review", {"text": "Example.", "target": target})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["mode"], "chatgpt")
        plan.review.assert_called_once_with("plan-test", "Example.", "", [])
        plan.review.side_effect = RuntimeError("ChatGPT plan usage limit reached.")
        self.assertEqual(self.request("POST", "/api/review", {"text": "Example.", "target": target})[0], 503)
        self.assertEqual(self.request("POST", "/api/review", {"text": "Legacy tab."})[0], 409)
        self.assertEqual(self.request("POST", "/api/chatgpt/disconnect", {})[0], 200)
        auth.sign_out.assert_called_once()
        self.assertEqual(self.server.selection, ("chatgpt", ""))
        self.assertEqual(self.request("POST", "/api/review", {"text": "Old tab.", "target": target})[0], 409)
        self.reviewer.review.assert_not_called()
        self.assertEqual(self.request("POST", "/api/review/mode", {"mode": "api_key"})[0], 200)
        self.assertEqual(self.request("POST", "/api/review", {"text": "Example."})[0], 200)
        self.reviewer.review.assert_called_once_with("Example.", "", [])

    def test_cross_origin_and_busy_plan_actions_do_not_start_sign_in(self):
        self.server.chatgpt = auth = Mock()
        self.assertEqual(self.request("POST", "/api/chatgpt/connect", {},
                                      Origin="https://elsewhere.example")[0], 403)
        with self.server.review_lock:
            self.assertEqual(self.request("POST", "/api/chatgpt/connect", {})[0], 409)
        auth.start.assert_not_called()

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
