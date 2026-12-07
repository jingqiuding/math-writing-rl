import base64
import hashlib
import importlib.util
import json
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import ProxyHandler, build_opener

from mathwriting_rl.chatgpt_auth import ChatGPTAuth, ISSUER, PLAN_SCOPE, RESOURCE, REVOKE, TOKEN, _identity


class ChatGPTAuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "private"
        self.auth = ChatGPTAuth(self.path)
        self.http = build_opener(ProxyHandler({}))
        # OAuth transport and signature verification have separate tests.
        self.fields = {"token_type": "Bearer", "access_token": "access-for-test",
                       "refresh_token": "refresh-for-test", "id_token": "id-for-test",
                       "scope": "openid resource.invoke " + PLAN_SCOPE, "expires_in": 3600}
        self.provider = self.enterContext(patch("mathwriting_rl.chatgpt_auth._oauth_request", return_value=self.fields))
        self.identity = self.enterContext(patch("mathwriting_rl.chatgpt_auth._identity",
                                                return_value={"sub": "subject", "email": "author@example.org"}))
        self.enterContext(patch("mathwriting_rl.chatgpt_auth._jwt_library"))
        self.addCleanup(self.auth.close)

    def start(self):
        url = self.auth.start()["url"]
        self.assertEqual(urlsplit(url).netloc, "auth.openai.com")
        return {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}

    def callback(self, query, **args):
        return self.http.open(query["redirect_uri"] + "?" + urlencode(args), timeout=3).read().decode()

    def test_click_starts_loopback_with_fresh_pkce_and_account_bound_id(self):
        self.assertFalse(self.auth.status()["connected"])
        self.assertFalse(self.auth.status()["registered"])
        self.assertFalse(self.path.exists())
        query = self.start()
        self.assertTrue(self.auth.status()["connecting"])
        self.assertEqual(query["client_id"], "dynamic_agent_client")
        self.assertEqual(query["agent_name_hint"], "Margin")
        self.assertEqual(query["resource"], RESOURCE)
        self.assertIn(PLAN_SCOPE, query["scope"].split())
        self.assertEqual(query["code_challenge_method"], "S256")
        self.assertEqual(urlsplit(query["redirect_uri"]).hostname, "127.0.0.1")
        self.assertEqual(urlsplit(query["redirect_uri"]).path, "/auth/callback")
        self.assertRegex(query["ext_agent_host_id"], "^urn:uuid:")
        with self.assertRaises(HTTPError) as invalid:
            self.callback(query, state="wrong", code="ignore", client_id="oaiapp_1")
        self.assertEqual(invalid.exception.code, 400)
        self.provider.assert_not_called()
        self.assertTrue(self.auth.status()["connecting"])
        self.callback(query, state=query["state"], code="code1", client_id="oaiapp_1")
        url, fields = self.provider.call_args.args
        self.assertEqual(url, TOKEN)
        self.assertEqual(fields["client_id"], "oaiapp_1")
        self.assertEqual(fields["redirect_uri"], query["redirect_uri"])
        challenge = base64.urlsafe_b64encode(hashlib.sha256(fields["code_verifier"].encode()).digest())
        self.assertEqual(query["code_challenge"], challenge.decode().rstrip("="))
        self.identity.assert_called_with("id-for-test", "oaiapp_1", query["nonce"])
        self.assertTrue(self.auth.status()["connected"])
        self.assertEqual(self.auth.access_token(), "access-for-test")
        self.auth.sign_out()
        self.provider.assert_called_with(REVOKE, {"token": "refresh-for-test",
                                                "token_type_hint": "refresh_token", "client_id": "oaiapp_1"})
        self.auth = ChatGPTAuth(self.path)
        self.addCleanup(self.auth.close)
        self.assertTrue(self.auth.status()["registered"])
        returning = self.start()
        self.assertNotIn("agent_name_hint", returning)
        self.assertEqual(returning["ext_agent_host_id"], query["ext_agent_host_id"])
        self.assertNotEqual(returning["nonce"], query["nonce"])
        self.assertNotEqual(returning["state"], query["state"])
        self.assertEqual(returning["client_id"], "oaiapp_1")
        calls = self.provider.call_count
        self.callback(returning, state=returning["state"], code="code2", client_id="wrong-client")
        self.assertEqual(self.provider.call_count, calls)
        self.assertFalse(self.auth.status()["connected"])
        db = self.path / "registration.sqlite3"
        self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o600)
        for secret in ("access-for-test", "refresh-for-test", "id-for-test", "author@example.org"):
            self.assertNotIn(secret.encode(), db.read_bytes())

    def test_deny_close_and_missing_plan_scope(self):
        query = self.start()
        self.callback(query, state=query["state"], error="access_denied", code="ignored")
        self.provider.assert_not_called()
        self.assertFalse(self.auth.status()["connecting"])
        self.assertFalse(self.auth.status()["connected"])
        query = self.start()
        self.fields.clear()
        self.fields.update(scope="openid profile", id_token="id-for-test")
        self.callback(query, state=query["state"], client_id="oaiapp_1", code="yes")
        self.assertTrue(self.auth.status()["signed_in"])
        self.assertFalse(self.auth.status()["connected"])
        with self.assertRaisesRegex(RuntimeError, "allow"):
            self.auth.access_token()
        query = self.start()
        self.assertEqual(query["prompt"], "consent")
        self.auth.sign_out()
        self.assertFalse(self.auth.status()["connecting"])

    def test_refresh_rotates_and_keeps_grant_if_scope_is_omitted(self):
        query = self.start()
        self.fields["expires_in"] = 5
        self.callback(query, state=query["state"], client_id="oaiapp_1", code="code")
        self.provider.return_value = {"access_token": "access2", "refresh_token": "refresh2",
                                      "expires_in": 3600, "token_type": "Bearer"}
        self.assertEqual(self.auth.access_token(), "access2")
        self.provider.assert_called_with(TOKEN, {"grant_type": "refresh_token", "resource": RESOURCE,
                                               "refresh_token": "refresh-for-test", "client_id": "oaiapp_1"})
        self.auth.sign_out()
        self.assertEqual(self.provider.call_args.args[1]["token"], "refresh2")

    def test_failed_exchange_retains_registration_and_identity_mismatch_denies_reattachment(self):
        query = self.start()
        self.provider.side_effect = RuntimeError("Test failure")
        self.callback(query, state=query["state"], client_id="oaiapp_1", code="code")
        self.assertFalse(self.auth.status()["connected"])
        self.provider.side_effect = None
        query = self.start()
        self.assertEqual(query["client_id"], "oaiapp_1")
        self.callback(query, state=query["state"], code="code")
        self.auth.sign_out()
        query = self.start()
        self.identity.return_value = {"sub": "another"}
        self.callback(query, state=query["state"], code="code")
        self.assertFalse(self.auth.status()["connected"])
        self.assertIn("identity differs", self.auth.status()["detail"])

    def test_refresh_rejects_a_changed_verified_identity(self):
        query = self.start()
        self.fields["expires_in"] = 1
        self.callback(query, state=query["state"], client_id="oaiapp_1", code="code")
        self.identity.return_value = {"sub": "different"}
        with self.assertRaisesRegex(RuntimeError, "confirm"):
            self.auth.access_token()
        self.assertFalse(self.auth.status()["connected"])
        self.assertTrue(self.auth.status()["registered"])


@unittest.skipUnless(importlib.util.find_spec("jwt") and importlib.util.find_spec("cryptography"),
                     "requires review extra")
class IdentityTests(unittest.TestCase):
    def test_signed_identity_requires_expected_issuer_audience_nonce_and_expiry(self):
        import jwt
        from cryptography.hazmat.primitives.asymmetric import rsa
        key = rsa.generate_private_key(65537, 2048)
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
        jwk["kid"] = "test-kid"
        now = int(time.time())
        claims = {"iss": ISSUER, "aud": "oaiapp_1", "sub": "user",
                  "exp": now + 60, "iat": now, "nonce": "nonce"}
        with patch("mathwriting_rl.chatgpt_auth._oauth_request", return_value={"keys": [jwk]}) as fetch:
            token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test-kid"})
            self.assertEqual(_identity(token, "oaiapp_1", "nonce")["sub"], "user")
            fetch.assert_called_with(ISSUER + "/.well-known/jwks.json")
            for invalid in ({"iss": "another"}, {"aud": "oaiapp_2"}, {"nonce": "wrong"},
                            {"exp": now - 60}, {"azp": "other"}, {"sub": ""}):
                token = jwt.encode({**claims, **invalid}, key, algorithm="RS256", headers={"kid": "test-kid"})
                with self.subTest(invalid=invalid), self.assertRaisesRegex(RuntimeError, "identity"):
                    _identity(token, "oaiapp_1", "nonce")
