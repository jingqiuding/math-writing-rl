import json
from http.client import HTTPConnection
from threading import Thread
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.parse import quote

from mathwriting_rl.polish_app import PolishServer


class PaperRouteTests(TestCase):
    def setUp(self):
        self.reviewer, self.auth = Mock(), Mock()
        self.reviewer.status.return_value = {
            "ready": True, "host": "example.test", "model": "paper-editor",
            "base_url": "https://example.test/v1", "detail": "Ready",
        }
        self.reviewer.review.return_value = {"findings": []}
        self.server = PolishServer(0, Mock(), self.reviewer, self.auth)
        self.server.plan_reviewer = self.plan = Mock()
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def upload(self, text, filename="paper.txt", **headers):
        return self.request("POST", "/api/review/paper", text.encode(), {
            "X-Paper-Name": quote(filename, safe=""), "Content-Type": "application/octet-stream", **headers,
        })

    def section(self, body):
        return self.request("POST", "/api/review/paper/section", json.dumps(body),
                            {"Content-Type": "application/json"})

    def current_request(self):
        status, info = self.request("GET", "/api/review/status")
        self.assertEqual(status, 200)
        target = ({"mode": "chatgpt", "model": info["plan_model"]} if info["mode"] == "chatgpt"
                  else {"model": info["model"], "base_url": info["base_url"]})
        return {"target": target, "connection_revision": info["connection_revision"], "text": "A theorem."}

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_upload_is_local_and_review_reaches_the_end_of_a_long_paper(self, search):
        paragraphs = [f"Claim {i}. " + ("The proof bounds the number of edges. " * 14)
                      for i in range(70)]
        paragraphs.append("Final theorem. The optimal bound is attained.")
        body = "\n\n".join(paragraphs)
        self.assertGreater(len(body), 24_000)
        status, paper = self.upload(body, filename="proof π.md")
        self.assertEqual(status, 200, paper)
        self.assertEqual(paper["filename"], "proof π.md")
        self.assertGreater(len(paper["chunks"]), 1)
        self.reviewer.review.assert_not_called()
        self.plan.review.assert_not_called()
        search.assert_not_called()

        target = self.current_request()
        sent = []
        for chunk in paper["chunks"]:
            self.assertTrue(chunk["label"])
            text = chunk["text"]
            self.assertLessEqual(len(text), 12_000)
            status, report = self.section({**target, "text": text, "document_context": "Earlier definitions."})
            self.assertEqual(status, 200, report)
            self.assertEqual(report["findings"], [])
            self.reviewer.review.assert_called_with(text, "", [], document_context="Earlier definitions.")
            sent.append(text)
        # Paragraph/section splitting may move whitespace across chunk boundaries.
        self.assertEqual("".join("".join(sent).split()), "".join(body.split()))
        self.assertIn(paragraphs[-1], sent[-1])
        self.assertEqual(self.reviewer.review.call_count, len(sent))
        search.assert_not_called()

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_upload_rejects_oversized_cross_origin_and_invalid_content(self, search):
        self.assertEqual(self.upload("text", Origin="https://elsewhere.example")[0], 403)
        self.assertEqual(self.upload("", **{"Content-Length": str(21 * 1024 * 1024)})[0], 413)
        self.assertEqual(self.upload("text", **{"Content-Type": "text/plain"})[0], 415)
        self.assertIn(self.upload("text", filename="paper.zip")[0], (400, 415))
        self.assertEqual(self.upload("not a PDF", filename="proof.pdf")[0], 400)
        self.assertEqual(self.upload(" ")[0], 400)
        self.reviewer.review.assert_not_called()
        self.plan.review.assert_not_called()
        search.assert_not_called()

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_section_checks_connection_and_limits_before_sending_any_content(self, search):
        first = self.current_request()
        data = {**first, "query": "graph theory"}
        missing = dict(data)
        missing.pop("connection_revision")
        self.assertIn(self.section(missing)[0], (400, 409))
        self.assertEqual(self.section({**data, "target": {"model": "changed"}})[0], 409)
        self.assertEqual(self.section({**data, "document_context": "x" * 4001})[0], 413)
        self.assertEqual(self.section({**data, "text": "x" * 12_001})[0], 413)
        with self.server.review_lock:
            self.assertEqual(self.section(data)[0], 409)
        # Same model, same endpoint, newly selected credentials in another tab.
        self.server.select_connection("api_key")
        self.assertEqual(self.section(data)[0], 409)
        self.reviewer.status.return_value["ready"] = False
        status, _ = self.section({**self.current_request(), "query": "graph theory"})
        self.assertEqual(status, 503)
        self.reviewer.review.assert_not_called()
        self.plan.review.assert_not_called()
        search.assert_not_called()

    @patch("mathwriting_rl.polish_app.search_literature")
    def test_sections_reuse_literature_and_stop_on_provider_failure(self, search):
        sources = [{"id": "R1", "title": "Example"}]
        search.return_value = sources
        data = {**self.current_request(), "query": "graph theory", "bibliography": "Berge",
                "document_context": "Notation from section one."}
        self.reviewer.review.side_effect = [RuntimeError("Provider unavailable."), {"findings": []}]
        status, error = self.section(data)
        self.assertEqual(status, 503)
        self.assertIn("unavailable", error["error"])
        status, report = self.section({**data, "text": "Another section."})
        self.assertEqual(status, 200, report)
        self.reviewer.review.assert_called_with("Another section.", "Berge", sources,
                                               document_context="Notation from section one.")
        search.assert_called_once_with("graph theory")
        self.plan.review.assert_not_called()

    def test_section_uses_the_selected_plan_model_and_context(self):
        self.auth.status.return_value = {"connected": True, "connecting": False}
        self.server.select_connection("chatgpt", "plan-reviewer")
        self.plan.review.return_value = {"findings": []}
        data = {**self.current_request(), "document_context": "The paper counts edges."}
        status, report = self.section(data)
        self.assertEqual(status, 200, report)
        self.assertEqual(report["model"], "plan-reviewer")
        self.plan.review.assert_called_once_with("plan-reviewer", "A theorem.", "", [],
                                                document_context="The paper counts edges.")
        self.reviewer.review.assert_not_called()
