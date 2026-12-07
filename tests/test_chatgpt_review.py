import io
import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from mathwriting_rl.chatgpt_review import ChatGPTReviewer


PASSAGE = "Every maximal matching is a maximum matching."
BIB = "An already cited paper."
SOURCE = {"id": "r1", "title": "An already cited paper", "authors": "A. Author", "year": 2020}
NOTE = {
    "kind": "reasoning", "assessment": "counterexample", "title": "Check a path",
    "quote": PASSAGE, "explanation": "The middle edge of a four-vertex path is a maximal matching.",
    "next_step": "Compare its size with the matching using the two outer edges.", "source_id": None,
}


def catalog():
    entries = [
        {"slug": "sol", "display_name": "Sol", "visibility": "list"},
        {"slug": "hidden", "display_name": "Private", "visibility": "hide"},
        {"slug": "other-text", "display_name": "Other", "visibility": "list"},
    ]
    return io.BytesIO(json.dumps({"models": entries}).encode())


def events(*items):
    frames = []
    for item in items:
        if item == "[DONE]":
            frames.append(b"data: [DONE]\n\n")
        else:
            frames.append(b"event: " + item["type"].encode() + b"\r\ndata: "
                          + json.dumps(item).encode() + b"\r\n\r\n")
    return io.BytesIO(b": keep-alive\r\n\r\n" + b"".join(frames))


class ChatGPTReviewTests(unittest.TestCase):
    def setUp(self):
        self.auth = Mock()
        self.auth.access_token.return_value = "fake-test-oauth-token"
        self.reviewer = ChatGPTReviewer(self.auth)

    def test_catalog_preserves_order_and_uses_the_account_catalog_contract(self):
        with patch.object(self.reviewer._http, "open", side_effect=[catalog(), catalog()]) as call:
            self.assertEqual(self.reviewer.catalog(), [{"slug": "sol", "display_name": "Sol"},
                                                       {"slug": "other-text", "display_name": "Other"}])
            self.assertEqual(self.reviewer.models(), ["sol", "other-text"])
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/models")
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-test-oauth-token")
        for invalid in (b'{"data":[{"id":"api-model"}]}', b'{"models":"unexpected"}'):
            with self.subTest(invalid=invalid), patch.object(self.reviewer._http, "open", return_value=io.BytesIO(invalid)):
                with self.assertRaisesRegex(RuntimeError, "model catalog"):
                    self.reviewer.models()

    def test_live_request_contract_and_grounded_complete_output(self):
        content = json.dumps({"findings": [NOTE, dict(NOTE, quote="A fabricated passage.")]})
        stream = events({"type": "response.created"}, {"type": "response.output_text.delta", "delta": content[:8]},
                        {"type": "response.output_text.delta", "delta": content[8:]},
                        {"type": "response.completed", "response": {"status": "completed"}})
        with patch.object(self.reviewer._http, "open", side_effect=[catalog(), stream]) as call:
            result = self.reviewer.review("sol", PASSAGE, BIB, [SOURCE])
        self.assertEqual([entry["title"] for entry in result["findings"]], ["Check a path"])
        self.auth.access_token.assert_called_once_with()
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-test-oauth-token")
        self.assertEqual(request.get_header("Accept"), "text/event-stream")
        body = json.loads(request.data)
        self.assertEqual(set(body), {"input", "model", "instructions", "store", "stream"})
        self.assertFalse(body["store"])
        self.assertTrue(body["stream"])
        self.assertEqual(body["model"], "sol")
        self.assertEqual(body["input"][0]["role"], "user")
        self.assertEqual(json.loads(body["input"][0]["content"]),
                         {"manuscript": PASSAGE, "bibliography": BIB, "candidates": []})
        self.assertNotIn(PASSAGE, body["instructions"])

    def test_pending_text_is_never_returned_without_completion(self):
        delta = {"type": "response.output_text.delta", "delta": '{"findings":[]}'}
        for stream in (events(delta), events(delta, "[DONE]"),
                       events(delta, {"type": "response.incomplete"})):
            with patch.object(self.reviewer._http, "open", side_effect=[catalog(), stream]):
                with self.assertRaisesRegex(RuntimeError, "complet"):
                    self.reviewer.review("sol", PASSAGE, "", [])

    def test_polish_stream_uses_selected_plan_and_returns_restored_edit(self):
        stream = events({"type": "response.output_text.delta", "delta": "We use "},
                        {"type": "response.output_text.delta", "delta": "<<MATH_0000>>."},
                        {"type": "response.completed"})
        with patch.object(self.reviewer._http, "open", side_effect=[catalog(), stream]) as call:
            self.assertEqual(self.reviewer.polish("sol", "We make use of $x$."), ["We use $x$."])
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-test-oauth-token")
        body = json.loads(request.data)
        self.assertEqual(body["model"], "sol")
        self.assertFalse(body["store"])
        self.assertIn("We make use of <<MATH_0000>>.", body["input"][0]["content"])
        self.assertNotIn("We make use of", body["instructions"])

    def test_polish_rejects_incomplete_refused_and_ineligible_requests(self):
        delta = {"type": "response.output_text.delta", "delta": "We use <<MATH_0000>>."}
        for last in ({"type": "response.incomplete"}, {"type": "response.refusal.done"}):
            stream = events(delta, last, {"type": "response.completed"})
            with self.subTest(last=last), patch.object(self.reviewer._http, "open", side_effect=[catalog(), stream]):
                with self.assertRaisesRegex(RuntimeError, "complet|declined"):
                    self.reviewer.polish("sol", "We make use of $x$.")
        with patch.object(self.reviewer._http, "open", return_value=catalog()) as call:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                self.reviewer.polish("hidden", PASSAGE)
            self.assertEqual(call.call_count, 1)
            self.assertIsNone(call.call_args.args[0].data)

    def test_usage_failure_after_deltas_is_sanitized(self):
        for kind in ("response.failed", "error"):
            error = {"code": "subscription_sharing_usage_limit_exceeded", "message": PASSAGE}
            event = {"type": kind, "response": {"error": error}} if kind == "response.failed" else {"type": kind, **error}
            stream = events({"type": "response.output_text.delta", "delta": PASSAGE}, event)
            with self.subTest(kind=kind), patch.object(self.reviewer._http, "open", side_effect=[catalog(), stream]):
                with self.assertRaisesRegex(RuntimeError, "ChatGPT Settings") as caught:
                    self.reviewer.review("sol", PASSAGE, "", [])
                self.assertNotIn(PASSAGE, str(caught.exception))

    def test_access_failure_or_hidden_model_never_sends_the_passage(self):
        with patch.object(self.reviewer._http, "open", return_value=catalog()) as call:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                self.reviewer.review("hidden", PASSAGE, "", [])
            self.assertEqual(call.call_count, 1)
            self.assertIsNone(call.call_args.args[0].data)
        self.auth.access_token.side_effect = RuntimeError("Sign in again.")
        with patch.object(self.reviewer._http, "open") as call:
            with self.assertRaisesRegex(RuntimeError, "Sign in again"):
                self.reviewer.review("sol", PASSAGE, "", [])
            call.assert_not_called()

    def test_direct_admission_errors_and_expired_token_are_sanitized(self):
        for status, body, hint in [
            (401, {"detail": PASSAGE}, "Reconnect"),
            (403, {"error": {"code": "subscription_sharing_user_not_eligible", "message": PASSAGE}}, "unavailable"),
            (400, {"error": {"code": "subscription_sharing_unsupported_capability", "message": PASSAGE}}, "available"),
            (503, {"detail": PASSAGE}, "Try again later"),
        ]:
            error = HTTPError("https://api.openai.com/v1/models", status, PASSAGE, {},
                              io.BytesIO(json.dumps(body).encode()))
            with self.subTest(status=status), patch.object(self.reviewer._http, "open", side_effect=error) as call:
                with self.assertRaisesRegex(RuntimeError, hint) as caught:
                    self.reviewer.models()
                self.assertNotIn(PASSAGE, str(caught.exception))
                self.assertNotIn("fake-test-oauth-token", str(caught.exception))
                self.assertIn(f"HTTP {status}", str(caught.exception))
                self.assertEqual(call.call_count, 1)
