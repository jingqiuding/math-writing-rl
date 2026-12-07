import json
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import Mock

from mathwriting_rl.polish_app import PolishServer


class PolishAppTests(unittest.TestCase):
    def setUp(self):
        self.editor = Mock()
        self.editor.status.return_value = {"ready": True, "model": "test", "adapter": "test"}
        self.server = PolishServer(0, self.editor)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        self.addCleanup(conn.close)
        conn.request(method, path, body, headers or {})
        response = conn.getresponse()
        return response.status, response.read()

    def post(self, text):
        return self.request("POST", "/api/suggest", json.dumps({"text": text}),
                            {"Content-Type": "application/json"})

    def test_polish_page_has_labeled_controls_for_both_cloud_model_ids(self):
        status, content = self.request("GET", "/?model=cloud")
        self.assertEqual(status, 200)
        page = content.decode()
        for tag, field in (("input", "cloud-model-id"), ("select", "cloud-plan-model")):
            with self.subTest(field=field):
                self.assertRegex(page, rf'<{tag}\b[^>]*\bid="{field}"')
                self.assertRegex(page, rf'<label\b[^>]*\bfor="{field}"')

    def test_real_routes_and_individually_applicable_edits(self):
        for resource in ("/", "/app.js", "/styles.css"):
            status, content = self.request("GET", resource)
            self.assertEqual(status, 200)
            self.assertTrue(content)
        self.assertTrue(json.loads(self.request("GET", "/api/status")[1])["ready"])
        draft = "In order to bound the error, we compare the sums."
        edited = "To bound the error, we compare the sums."
        self.editor.generate.return_value = [edited]
        status, body = self.post(draft)
        self.assertEqual(status, 200)
        changes = json.loads(body)["suggestions"]
        self.assertTrue(changes)
        result = draft
        for change in reversed(changes):
            start, end = change["start"], change["end"]
            self.assertEqual(result[start:end], change["original"])
            result = result[:start] + change["replacement"] + result[end:]
        self.assertEqual(result, edited)
        self.editor.generate.assert_called_once_with(draft)

    def test_invalid_input_and_concurrent_requests_do_not_start_inference(self):
        self.assertEqual(self.post(" ")[0], 400)
        self.assertEqual(self.post("x" * 4001)[0], 413)
        with self.server.generation_lock:
            self.assertEqual(self.post("Some text.")[0], 409)
        self.editor.generate.assert_not_called()
        self.editor.generate.side_effect = RuntimeError("Missing model.")
        status, body = self.post("Some text.")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body)["error"], "Missing model.")
        self.editor.generate.side_effect = None
        self.editor.generate.return_value = []
        self.assertEqual(json.loads(self.post("Some text.")[1])["suggestions"], [])
