import io
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch
from urllib.error import HTTPError

from mathwriting_rl.manuscript_review import Reviewer


PASSAGE = "Every maximal matching is maximum. Consider a four-vertex path."
SOURCE = {
    "id": "r1", "title": "A Study of Matchings", "authors": "A. Example",
    "year": 2020, "doi": "10.1234/example", "url": "https://doi.org/10.1234/example",
}
NOTE = {
    "kind": "reasoning", "assessment": "counterexample", "title": "Check the middle edge",
    "quote": "Every maximal matching is maximum.",
    "explanation": "On a four-vertex path the middle edge is maximal and the two outer edges form a larger matching.",
    "next_step": "Compare the two matchings on the path.", "source_id": None,
}


def completion(findings):
    return json.dumps({"choices": [{"message": {
        "content": json.dumps({"findings": findings})
    }, "finish_reason": "stop"}]}).encode()


class ManuscriptReviewTests(unittest.TestCase):
    def reviewer(self, base="http://localhost:8000/v1", **variables):
        with patch.dict(os.environ, {"MARGIN_REVIEW_BASE_URL": base,
                                     "MARGIN_REVIEW_MODEL": "test", **variables}, clear=True):
            return Reviewer()

    def result(self, notes, text=PASSAGE, bibliography=""):
        reviewer = self.reviewer()
        with patch.object(reviewer._http, "open", return_value=io.BytesIO(completion(notes))):
            return reviewer.review(text, bibliography, [SOURCE])["findings"]

    def test_background_passages_can_inform_a_review_but_cannot_anchor_a_note(self):
        reviewer = self.reviewer()
        context = "Section one assumes a bipartite graph."
        response = completion([NOTE, {**NOTE, "quote": context}])
        with patch.object(reviewer._http, "open", return_value=io.BytesIO(response)) as call:
            findings = reviewer.review(PASSAGE, "", [], document_context=context)["findings"]
        body = json.loads(call.call_args.args[0].data)
        evidence = json.loads(body["messages"][-1]["content"])
        self.assertEqual(evidence["document_context"], context)
        self.assertEqual(evidence["manuscript"], PASSAGE)
        self.assertEqual([f["quote"] for f in findings], [NOTE["quote"]])

    def test_configuration_checks_destination_without_network_access(self):
        self.assertTrue(self.reviewer("http://[::1]:8080/v1").status()["ready"])
        self.assertFalse(self.reviewer(MARGIN_REVIEW_MODEL="").status()["ready"])
        self.assertFalse(self.reviewer("https://example.org/v1").status()["ready"])
        for base in ("http://example.org", "https://user:secret@example.org", "https://x/v1?secret",
                     "http://localhost:invalid"):
            with self.subTest(base=base):
                state = self.reviewer(base, MARGIN_REVIEW_API_KEY="private").status()
                self.assertFalse(state["ready"])
                self.assertNotIn("secret", str(state))
                self.assertNotIn("private", str(state))
        state = self.reviewer("https://example.org/v1", MARGIN_REVIEW_API_KEY="private").status()
        self.assertTrue(state["ready"])
        self.assertEqual(state["host"], "example.org")
        self.assertNotIn("private", str(state))

    def test_edit_settings_retains_key_only_for_current_normalized_endpoint(self):
        current = self.reviewer("https://EXAMPLE.org:443/v1/", MARGIN_REVIEW_API_KEY="key-one")
        same = current.with_settings("next model", "https://example.org/v1")
        self.assertEqual(same.status()["base_url"], "https://example.org/v1")
        self.assertTrue(same.status()["has_key"])
        self.assertEqual(same._key, "key-one")
        self.assertEqual(current.status()["model"], "test")
        for endpoint in ("https://example.org/other", "https://example.org/V1",
                         "https://other.example/v1", "https://example.org:9443/v1"):
            with self.subTest(endpoint=endpoint):
                changed = same.with_settings("hosted", endpoint)
                self.assertFalse(changed.status()["ready"])
                self.assertFalse(changed.status()["has_key"])
                self.assertEqual(changed._key, "")
                returned = changed.with_settings("previous", "https://example.org/v1")
                self.assertFalse(returned.status()["has_key"])
        new = same.with_settings("hosted", "https://other.example/v1", "key-two")
        self.assertEqual(new._key, "key-two")
        self.assertTrue(new.status()["ready"])
        self.assertNotIn("key-two", str(new.status()))
        self.assertNotIn("key-one", str(same.status()))
        local = new.with_settings("local", "http://[0:0:0:0:0:0:0:1]:80/v1/")
        self.assertEqual(local.status()["base_url"], "http://[::1]/v1")
        self.assertFalse(local.status()["has_key"])
        self.assertTrue(local.status()["ready"])

    def test_invalid_settings_are_recoverable_and_leave_active_reviewer_intact(self):
        reviewer = self.reviewer("https://user:sensitive@example.org/v1",
                                 MARGIN_REVIEW_API_KEY="key-one")
        self.assertEqual(reviewer.status()["base_url"], "")
        self.assertFalse(reviewer.status()["has_key"])
        current = reviewer.with_settings("model", "https://example.org/v1", "key-two")
        with patch("urllib.request.OpenerDirector.open") as network:
            for model, base, key in [
                ("", "https://example.org", ""), ("x" * 257, "https://example.org", ""),
                ("ID\n", "https://example.org", ""), ([], "https://example.org", ""),
                ("fine", "https://example.org:65536", ""), ("fine", "https://x/v1?sensitive", ""),
                ("fine", "https://x/v1#sensitive", ""), ("fine", "http://[::1]foreign/v1", ""),
                ("fine", "https://example.org/v1", "sensitive\n"), ("fine", "", "sensitive"),
                ("fine", "https://example.org", "not a bearer key"), ("fine", "https://x", None),
            ]:
                with self.subTest(model=model, base=base):
                    with self.assertRaises(ValueError) as caught:
                        current.with_settings(model, base, key)
                    self.assertNotIn("sensitive", str(caught.exception))
            self.assertTrue(current.with_settings("test", "https://example.org/v1").status()["ready"])
            network.assert_not_called()
        self.assertEqual(current.status()["model"], "model")
        self.assertTrue(current.status()["has_key"])

    def test_adding_missing_model_can_reuse_key_supplied_at_startup(self):
        initial = self.reviewer("https://example.org/v1", MARGIN_REVIEW_API_KEY="initial-key",
                                MARGIN_REVIEW_MODEL="")
        self.assertFalse(initial.status()["ready"])
        self.assertTrue(initial.status()["has_key"])
        self.assertTrue(initial.with_settings("review", initial.status()["base_url"]).status()["ready"])

    def test_accepts_only_unique_passage_evidence_and_retrieved_citations(self):
        literature = dict(NOTE, kind="literature", assessment="candidate_reference", source_id="r1")
        fabricated = dict(literature, source_id=["invented"])
        notes = [dict(NOTE, quote="Invented quotation"), fabricated, NOTE, NOTE,
                 dict(NOTE, kind="simplification", assessment="suggestion", source_id="r1"),
                 dict(literature, title="See 10.1234/fabricated"), dict(literature)]
        findings = self.result(notes)
        self.assertEqual(len(findings), 2)
        self.assertEqual(findings[0]["quote"], NOTE["quote"])
        self.assertIsNone(findings[0]["source"])
        self.assertEqual(findings[1]["source"], SOURCE)
        for bibliography in ("See 10.1234/EXAMPLE.", "A STUDY of Matchings."):
            self.assertEqual(len(self.result(notes, bibliography=bibliography)), 1)
        self.assertEqual(len(self.result(notes, bibliography="See 10.1234/example.part2.")), 2)
        with self.assertRaisesRegex(RuntimeError, "matched to the passage"):
            self.result([dict(NOTE, quote="aa")], text="aaa")
        self.assertEqual(self.result([]), [])

    def test_errors_redact_provider_body_and_reject_incomplete_generations(self):
        reviewer = self.reviewer()
        error = HTTPError("http://localhost:8000", 403, PASSAGE, {}, io.BytesIO(PASSAGE.encode()))
        with patch.object(reviewer._http, "open", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "HTTP 403") as caught:
                reviewer.review(PASSAGE, "", [])
            self.assertNotIn(PASSAGE, str(caught.exception))
        for response in (b"oops", b"x" * 262145, completion([]).replace(b'"stop"', b'"length"')):
            with patch.object(reviewer._http, "open", return_value=io.BytesIO(response)):
                with self.assertRaisesRegex(RuntimeError, "unreadable"):
                    reviewer.review(PASSAGE, "", [])

    def test_404_distinguishes_structured_model_error_from_unknown_route(self):
        reviewer = self.reviewer()
        private = PASSAGE + " private-bearer-key"
        def provider_error(code):
            return json.dumps({"error": {"code": code, "message": private}}).encode()

        for body, hint in [
            (provider_error("model_not_found"), "API key’s access"),
            (provider_error("DeploymentNotFound"), "API key’s access"),
            (provider_error("not_found"), "base URL"),
            (provider_error({"unexpected": private}), "base URL"),
            (b"<html>model_not_found</html>", "base URL"),
            (b" " * 8193 + provider_error("model_not_found"), "base URL"),
        ]:
            with self.subTest(hint=hint):
                stream = io.BytesIO(body)
                error = HTTPError("http://localhost:8000", 404, private, {}, stream)
                with patch.object(reviewer._http, "open", side_effect=error):
                    with self.assertRaisesRegex(RuntimeError, hint) as caught:
                        reviewer.review(PASSAGE, "", [])
                self.assertIn("HTTP 404", str(caught.exception))
                self.assertNotIn(PASSAGE, str(caught.exception))
                self.assertNotIn("private-bearer-key", str(caught.exception))
                self.assertTrue(stream.closed)

    def test_429_distinguishes_credit_balance_quota_rate_limits_and_unknown_causes(self):
        private = PASSAGE + " private-bearer-key"
        for host, code, kind, hint in [
            ("api.openai.com", "credit_balance_exhausted", "insufficient_quota", "exhausted API credit balance"),
            ("api.openai.com", "insufficient_quota", None, "OpenAI reports insufficient API quota"),
            ("provider.example", None, "insufficient_quota", "provider reports insufficient API quota"),
            ("provider.example", "billing_hard_limit_reached", None, "spending limits"),
            ("api.openai.com", "rate_limit_exceeded", "tokens", "temporary rate limit"),
            ("provider.example", None, None, "without a specific cause"),
        ]:
            with self.subTest(host=host, code=code, kind=kind):
                reviewer = self.reviewer(f"https://{host}/v1", MARGIN_REVIEW_API_KEY="private-bearer-key")
                stream = io.BytesIO(json.dumps({"error": {"message": private, "code": code,
                                                         "type": kind}}).encode())
                error = HTTPError(reviewer.base_url, 429, private, {}, stream)
                with patch.object(reviewer._http, "open", side_effect=error):
                    with self.assertRaisesRegex(RuntimeError, hint) as caught:
                        reviewer.review(PASSAGE, "", [])
                message = str(caught.exception)
                self.assertIn("HTTP 429", message)
                self.assertNotIn(PASSAGE, message)
                self.assertNotIn("private-bearer-key", message)
                if code == "credit_balance_exhausted":
                    self.assertIn("OpenAI Platform billing", message)
                if host != "api.openai.com":
                    self.assertNotIn("OpenAI", message)
                self.assertTrue(stream.closed)

    def test_end_to_end_loopback_request_and_structured_findings(self):
        seen = []

        class Provider(BaseHTTPRequestHandler):
            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                seen.append((self.path, self.headers.get("Authorization"), json.loads(data)))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(completion([NOTE]))

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Provider) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            try:
                reviewer = self.reviewer(f"http://127.0.0.1:{server.server_port}/v1",
                                         MARGIN_REVIEW_API_KEY="fake-test-token")
                result = reviewer.review(PASSAGE, "", [SOURCE])
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result["findings"][0]["assessment"], "counterexample")
        path, auth, body = seen[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(auth, "Bearer fake-test-token")
        self.assertEqual(body["model"], "test")
        facts = json.loads(body["messages"][1]["content"])
        self.assertEqual(facts["manuscript"], PASSAGE)
        self.assertEqual(facts["candidates"][0]["id"], SOURCE["id"])
        self.assertNotIn(PASSAGE, body["messages"][0]["content"])

    def test_polish_uses_adapter_prompt_and_restores_notation(self):
        reviewer = self.reviewer("https://editor.example/v1", MARGIN_REVIEW_API_KEY="test-key")
        text = r"We make use of $x$ from \cite{smith}."
        edited = "We use <<MATH_0000>> from <<CITE_0000>>."
        raw = {"choices": [{"finish_reason": "stop", "message": {"content": edited}}]}
        with patch.object(reviewer._http, "open", return_value=io.BytesIO(json.dumps(raw).encode())) as call:
            self.assertEqual(reviewer.polish(text), [r"We use $x$ from \cite{smith}."])
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "https://editor.example/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        body = json.loads(request.data)
        self.assertEqual(body["model"], "test")
        self.assertNotIn("response_format", body)
        self.assertEqual([m["role"] for m in body["messages"]], ["user"])
        self.assertIn("Draft:\nWe make use of <<MATH_0000>> from <<CITE_0000>>.", body["messages"][0]["content"])

    def test_polish_withholds_damaged_math_and_rejects_partial_output(self):
        reviewer = self.reviewer()
        for candidate in ("NEEDS_REVIEW", "We use $y$.", "We use <<MATH_0000>> and <<MATH_0000>>."):
            raw = {"choices": [{"message": {"content": candidate}, "finish_reason": "stop"}]}
            with self.subTest(candidate=candidate), patch.object(
                reviewer._http, "open", return_value=io.BytesIO(json.dumps(raw).encode())
            ):
                self.assertEqual(reviewer.polish("We make use of $x$."), [])
        for finish, refusal in (("length", None), (None, None), ("stop", "declined")):
            raw = {"choices": [{"message": {"content": "We use the estimate.", "refusal": refusal},
                                "finish_reason": finish}]}
            with self.subTest(finish=finish, refusal=refusal), patch.object(
                reviewer._http, "open", return_value=io.BytesIO(json.dumps(raw).encode())
            ):
                with self.assertRaisesRegex(RuntimeError, "incomplete or unreadable"):
                    reviewer.polish("We make use of the estimate.")
