import json
from http.client import HTTPConnection
from threading import Thread
from unittest import TestCase
from unittest.mock import Mock

from mathwriting_rl.polish_app import PolishServer


DRAFT = "In order to bound the error by $x$, we compare the sums."
EDITED = "To bound the error by $x$, we compare the sums."


class CloudPolishRouteTests(TestCase):
    def setUp(self):
        self.editor, self.api, self.auth = Mock(), Mock(), Mock()
        self.editor.status.return_value = {"ready": True, "model": "local-editor", "adapter": "test.gguf"}
        self.api.status.return_value = {
            "ready": True, "model": "paper-editor", "host": "provider.example",
            "base_url": "https://provider.example/v1", "has_key": True, "detail": "Ready",
        }
        self.auth.status.return_value = {
            "connected": True, "connecting": False, "client_id": "example-registration",
            "account": "user@example.org", "detail": "Connected",
        }
        self.server = PolishServer(0, self.editor, self.api, self.auth)
        self.server.plan_reviewer = self.plan = Mock()
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def connection(self):
        status, data = self.request("GET", "/api/polish/connection")
        self.assertEqual(status, 200)
        return data

    def suggest(self, **options):
        return self.request("POST", "/api/suggest", {"text": DRAFT, **options})

    def select_plan(self):
        self.plan.catalog.return_value = [{"slug": "plan-editor", "display_name": "Plan Editor"}]
        self.assertEqual(self.request("GET", "/api/chatgpt/models")[0], 200)
        self.assertEqual(self.request("POST", "/api/review/mode",
                                      {"mode": "chatgpt", "model": "plan-editor"})[0], 200)
        return self.connection()

    def test_default_and_explicit_local_stay_local_with_plan_connected(self):
        self.select_plan()
        self.editor.generate.return_value = [EDITED]
        for options in ({}, {"source": "local"}):
            status, body = self.suggest(**options)
            self.assertEqual(status, 200)
            self.assertTrue(body["suggestions"])
        self.assertEqual(self.editor.generate.call_count, 2)
        self.plan.polish.assert_not_called()
        self.api.polish.assert_not_called()

    def test_cloud_api_returns_anchored_edit_and_filters_changed_formula(self):
        self.editor.status.return_value["ready"] = False
        connection = self.connection()
        self.assertTrue(connection["ready"])
        self.assertEqual(connection["mode"], "api_key")
        self.assertEqual(connection["host"], "provider.example")
        self.assertEqual(connection["model"], "paper-editor")
        self.api.polish.side_effect = [[EDITED], [EDITED.replace("$x$", "$y$")]]
        opts = {"source": "cloud", "target": connection["target"]}
        status, body = self.suggest(**opts)
        self.assertEqual(status, 200)
        self.assertEqual(len(body["suggestions"]), 1)
        change = body["suggestions"][0]
        self.assertEqual(DRAFT[change["start"]:change["end"]], change["original"])
        self.assertEqual(DRAFT[:change["start"]] + change["replacement"] + DRAFT[change["end"]:], EDITED)
        status, body = self.suggest(**opts)
        self.assertEqual(status, 200)
        self.assertEqual(body["suggestions"], [])
        self.api.polish.assert_called_with(DRAFT)
        self.editor.generate.assert_not_called()
        self.plan.polish.assert_not_called()

    def test_stale_or_missing_destination_never_routes_passage(self):
        old_api = self.connection()["target"]
        opts = {"source": "cloud"}
        self.assertEqual(self.suggest(**opts)[0], 409)
        self.assertEqual(self.suggest(**opts, target={"mode": "api_key"})[0], 409)
        for unexpected in ({"source": "invalid"}, {"source": "local", "target": old_api}):
            self.assertEqual(self.suggest(**unexpected)[0], 400)
        self.select_plan()
        self.assertEqual(self.suggest(**opts, target=old_api)[0], 409)
        self.editor.generate.assert_not_called()
        self.plan.polish.assert_not_called()
        self.api.polish.assert_not_called()

    def test_replacing_key_for_same_provider_invalidates_displayed_destination(self):
        previous = self.connection()
        self.api.with_settings.return_value = self.api
        settings = {"model": previous["model"], "base_url": self.api.status.return_value["base_url"],
                    "api_key": "example-replacement-key"}
        self.assertEqual(self.request("POST", "/api/review/settings", settings)[0], 200)
        new = self.connection()
        self.assertNotEqual(previous["target"], new["target"])
        self.assertNotIn(settings["api_key"], json.dumps(new))
        self.assertEqual(self.suggest(source="cloud", target=previous["target"])[0], 409)
        self.api.polish.assert_not_called()

    def test_same_model_on_a_second_chatgpt_account_needs_a_fresh_target(self):
        previous = self.select_plan()
        self.auth.start.return_value = {"url": "https://auth.openai.com/example"}
        self.assertEqual(self.request("POST", "/api/chatgpt/connect", {"new_account": True})[0], 200)
        self.auth.status.return_value["connecting"] = True
        self.assertIsNone(self.connection()["target"])
        self.auth.status.return_value.update(connecting=False, account="user2@example.org", client_id="second")
        current = self.select_plan()
        self.assertEqual(previous["model"], current["model"])
        self.assertNotEqual(previous["target"], current["target"])
        self.assertEqual(self.suggest(source="cloud", target=previous["target"])[0], 409)
        self.plan.polish.assert_not_called()
        self.api.polish.assert_not_called()

    def test_plan_failure_and_disconnect_do_not_fall_back_to_api_or_local(self):
        connection = self.select_plan()
        self.assertTrue(connection["ready"])
        self.assertEqual(connection["mode"], "chatgpt")
        self.assertEqual(connection["model"], "plan-editor")
        self.plan.polish.return_value = [EDITED]
        opts = {"source": "cloud", "target": connection["target"]}
        status, body = self.suggest(**opts)
        self.assertEqual(status, 200)
        self.assertTrue(body["suggestions"])
        self.plan.polish.assert_called_once_with("plan-editor", DRAFT)
        self.plan.polish.side_effect = RuntimeError("Plan usage exhausted.")
        status, body = self.suggest(**opts)
        self.assertEqual(status, 503)
        self.assertEqual(body["error"], "Plan usage exhausted.")
        self.assertEqual(self.request("POST", "/api/chatgpt/disconnect", {})[0], 200)
        self.auth.status.return_value["connected"] = False
        self.assertFalse(self.connection()["ready"])
        self.assertIsNone(self.connection()["target"])
        self.assertEqual(self.suggest(**opts)[0], 503)
        self.assertEqual(self.plan.polish.call_count, 2)
        self.editor.generate.assert_not_called()
        self.api.polish.assert_not_called()

    def test_unconfigured_provider_rejected_and_cloud_respects_provider_lock(self):
        target = self.connection()["target"]
        with self.server.review_lock:
            self.assertEqual(self.suggest(source="cloud", target=target)[0], 409)
        self.api.status.return_value.update(ready=False, detail="Set an API key.")
        self.assertIsNone(self.connection()["target"])
        self.assertEqual(self.suggest(source="cloud", target=target)[0], 503)
        self.api.polish.assert_not_called()
        self.plan.polish.assert_not_called()
        self.editor.generate.assert_not_called()
