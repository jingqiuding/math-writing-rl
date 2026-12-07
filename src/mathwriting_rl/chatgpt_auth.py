"""OAuth for a local Margin installation, using OpenAI's public SIWC endpoints."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
AUTHORIZE = ISSUER + "/api/accounts/authorize"
TOKEN = ISSUER + "/api/accounts/oauth/token"
REVOKE = ISSUER + "/api/accounts/oauth/revoke"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PLAN_SCOPE


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _GrantExpired(RuntimeError):
    pass


def _oauth_request(url: str, fields: dict | None = None) -> dict:
    body = urlencode(fields).encode() if fields is not None else None
    req = Request(url, data=body, headers={"Accept": "application/json"})
    try:
        with build_opener(_NoRedirect()).open(req, timeout=10) as response:
            raw = response.read(131073)
            if len(raw) > 131072:
                raise ValueError
            if url == REVOKE and not raw.strip():
                return {}
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError
            return value
    except HTTPError as exc:
        try:
            failure = json.loads(exc.read(8192))
        except (ValueError, OSError, HTTPException):
            failure = None
        finally:
            exc.close()
        code = failure.get("error") if isinstance(failure, dict) else None
        if isinstance(code, dict):
            code = code.get("code")
        if code in ("invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
                    "refresh_token_invalidated", "refresh_token_reused"):
            raise _GrantExpired("ChatGPT authorization expired. Continue with ChatGPT again.") from None
        raise RuntimeError("OpenAI could not complete the authorization request. Try signing in again.") from None
    except (OSError, HTTPException, ValueError, RecursionError):
        raise RuntimeError("Could not contact OpenAI to complete ChatGPT authorization. Try again.") from None


def _jwt_library():
    try:
        import jwt
        from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: F401
        return jwt
    except ImportError:
        raise RuntimeError('Install Margin’s review dependencies with python -m pip install ".[review]".') from None


def _identity(token, client_id, nonce=None):
    jwt = _jwt_library()
    try:
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        if header.get("alg") != "RS256" or not isinstance(kid, str) or not kid:
            raise ValueError
        keys = _oauth_request(ISSUER + "/.well-known/jwks.json")["keys"]
        matches = [k for k in keys if k.get("kid") == kid and k.get("kty") == "RSA"
                   and k.get("use", "sig") == "sig" and k.get("alg", "RS256") == "RS256"]
        if len(matches) != 1:
            raise ValueError
        required = ["iss", "aud", "sub", "exp", "iat"] + (["nonce"] if nonce is not None else [])
        claims = jwt.decode(token, jwt.algorithms.RSAAlgorithm.from_jwk(matches[0]),
                            algorithms=["RS256"], issuer=ISSUER, audience=client_id, leeway=5,
                            options={"require": required})
        if (not isinstance(claims["sub"], str) or not claims["sub"].strip()
                or (nonce is not None and (not isinstance(claims["nonce"], str)
                    or not secrets.compare_digest(claims["nonce"].encode(), nonce.encode())))
                or ("azp" in claims and claims["azp"] != client_id)
                or (isinstance(claims["aud"], list) and len(claims["aud"]) > 1
                    and claims.get("azp") != client_id)):
            raise ValueError
        return claims
    except (jwt.PyJWTError, KeyError, AttributeError, TypeError, ValueError, OverflowError):
        raise RuntimeError("The ChatGPT account identity could not be verified. Sign in again.") from None


@dataclass
class _Session:
    client: str
    account: str
    subject: str
    token: str
    refresh: str
    expires: float
    scopes: set[str]


def _session(response, client, account, subject, previous=None):
    token = response.get("access_token")
    refresh = response.get("refresh_token", "")
    expiry = response.get("expires_in")
    scopes = response.get("scope")
    if not (isinstance(scopes, str) or (scopes is None and previous is not None)):
        raise RuntimeError("ChatGPT returned incomplete sign-in credentials. Sign in again.")
    scopes = set(scopes.split()) if scopes is not None else previous.scopes
    if not token and previous is None and not scopes.intersection({"offline_access", PLAN_SCOPE}):
        return _Session(client, account, subject, "", "", 0, scopes)
    if (not isinstance(token, str) or not token.isascii() or not token.isprintable() or not token
            or not isinstance(refresh, str) or type(expiry) is not int or expiry <= 0
            or (not refresh and (previous is not None or "offline_access" in scopes))
            or str(response.get("token_type", "")).lower() != "bearer"):
        raise RuntimeError("ChatGPT returned incomplete sign-in credentials. Sign in again.")
    return _Session(client, account, subject, token, refresh, time.monotonic() + expiry, scopes)


class _Callback(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(3)
        super().setup()

    def log_message(self, *args):
        pass  # A callback URL contains a one-time authorization code.

    def do_GET(self):
        owner, pending = self.server.owner, self.server.pending
        path = urlsplit(self.path)
        port = self.server.server_port
        if self.headers.get("Host") != f"127.0.0.1:{port}" or path.path != "/auth/callback":
            self.send_error(404)
            return
        try:
            query = parse_qs(path.query, max_num_fields=16)
            if any(len(v) != 1 for v in query.values()):
                raise ValueError
            state = query.get("state", [""])[0]
            if not secrets.compare_digest(state.encode(), pending["state"].encode()):
                raise ValueError
        except ValueError:
            self.send_error(400, "Invalid sign-in callback")
            return
        try:
            owner._complete(pending, {k: v[0] for k, v in query.items()})
            message = "ChatGPT sign-in finished. Return to Margin to see your account and plan status."
        except (RuntimeError, OSError, sqlite3.Error) as exc:
            message = str(exc) if isinstance(exc, RuntimeError) else "Margin could not save its account registration."
            with owner._lock:
                if owner._pending is pending:
                    owner._detail = message
        finally:
            with owner._lock:
                if owner._pending is pending:
                    owner._pending = None
            pending["stop"].set()
        content = message.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(content)


class ChatGPTAuth:
    """Active credentials stay in memory; only installation and registration IDs persist."""

    def __init__(self, directory: Path | None = None):
        config_home = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
        self._directory = directory if directory is not None else config_home / "margin" / "sign-in"
        self._lock = threading.RLock()
        self._pending = None
        self._session = None
        self._registered = None
        self._detail = "Sign in to use your ChatGPT plan."

    def _db(self):
        self._directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        path = self._directory / "registration.sqlite3"
        os.close(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600))
        db = sqlite3.connect(path)
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS host (id INTEGER PRIMARY KEY, uri TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO host VALUES (1, ?)", (uuid.uuid4().urn,))
            db.execute("CREATE TABLE IF NOT EXISTS registration (client TEXT PRIMARY KEY, subject TEXT, used INTEGER)")
        return db

    def status(self):
        with self._lock:
            if self._registered is None:
                self._registered = False
                path = self._directory / "registration.sqlite3"
                if path.is_file():
                    try:
                        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                            self._registered = bool(db.execute("SELECT 1 FROM registration LIMIT 1").fetchone())
                    except sqlite3.Error:
                        pass
            s = self._session
            return {"connected": bool(s and PLAN_SCOPE in s.scopes),
                    "signed_in": s is not None, "connecting": self._pending is not None,
                    "account": s.account if s else "", "client_id": s.client if s else "", "registered": self._registered,
                    "detail": self._detail}

    def start(self, client_id=None):
        _jwt_library()
        with self._lock:
            if self._pending:
                return {"url": self._pending["url"]}
            try:
                with closing(self._db()) as db:
                    host = db.execute("SELECT uri FROM host WHERE id=1").fetchone()[0]
                    if client_id is None:
                        saved = db.execute("SELECT client,subject FROM registration ORDER BY used DESC LIMIT 1").fetchone()
                    elif client_id == "new":
                        saved = None
                    else:
                        saved = db.execute("SELECT client,subject FROM registration WHERE client=?", (client_id,)).fetchone()
                        if not saved:
                            raise ValueError("Unrecognized ChatGPT registration.")
                listener = HTTPServer(("127.0.0.1", 0), _Callback)
            except (OSError, sqlite3.Error):
                raise RuntimeError("Could not prepare local storage or a loopback listener for ChatGPT sign-in.") from None
            redirect = f"http://127.0.0.1:{listener.server_port}/auth/callback"
            verifier = secrets.token_urlsafe(48)
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
            params = {"response_type": "code", "scope": SCOPES, "resource": RESOURCE,
                      "ext_agent_host_id": host, "state": secrets.token_urlsafe(32),
                      "nonce": secrets.token_urlsafe(32), "code_challenge_method": "S256",
                      "code_challenge": challenge, "redirect_uri": redirect,
                      "client_id": saved[0] if saved else "dynamic_agent_client"}
            if not saved:
                params["agent_name_hint"] = "Margin"
            elif self._session and self._session.client == saved[0] and PLAN_SCOPE not in self._session.scopes:
                params["prompt"] = "consent"
            pending = {"state": params["state"], "nonce": params["nonce"], "verifier": verifier,
                       "redirect": redirect, "saved": saved, "stop": threading.Event(),
                       "url": AUTHORIZE + "?" + urlencode(params)}
            self._pending = pending
            listener.owner, listener.pending = self, pending
            listener.timeout = 0.25
            self._detail = "Finish signing in to ChatGPT in your browser."
            threading.Thread(target=self._listen, args=(listener, pending), daemon=True).start()
            return {"url": pending["url"]}

    def _listen(self, listener, pending):
        expires = time.monotonic() + 300
        with listener:
            while time.monotonic() < expires and not pending["stop"].is_set():
                listener.handle_request()
        with self._lock:
            if self._pending is pending:
                self._pending = None
                self._detail = "Sign-in timed out. Continue with ChatGPT again."

    def _complete(self, pending, query):
        if "error" in query:
            raise RuntimeError("ChatGPT sign-in was declined or interrupted. Return to Margin to try again.")
        saved = pending["saved"]
        client = query.get("client_id", saved[0] if saved else "")
        code = query.get("code")
        if (not re.fullmatch(r"[a-zA-Z0-9_.-]{1,256}", client) or client == "dynamic_agent_client"
                or (saved and client != saved[0]) or not code):
            raise RuntimeError("The ChatGPT registration callback was incomplete or inconsistent.")
        with self._lock:
            if self._pending is not pending:
                raise RuntimeError("This sign-in attempt has ended.")
            with closing(self._db()) as db, db:
                db.execute("INSERT OR IGNORE INTO registration VALUES (?,NULL,?)", (client, time.time_ns()))
            self._registered = True
        tokens = _oauth_request(TOKEN, {"grant_type": "authorization_code", "client_id": client,
                                       "code": code, "code_verifier": pending["verifier"],
                                       "redirect_uri": pending["redirect"], "resource": RESOURCE})
        claims = _identity(tokens.get("id_token"), client, pending["nonce"])
        account = claims.get("email") if isinstance(claims.get("email"), str) else None
        session = _session(tokens, client, account or "ChatGPT account", claims["sub"])
        with self._lock:
            if self._pending is not pending:
                raise RuntimeError("This sign-in attempt has ended.")
            with closing(self._db()) as db, db:
                previous = db.execute("SELECT subject FROM registration WHERE client=?", (client,)).fetchone()[0]
                if previous and claims["sub"] != previous:
                    raise RuntimeError("The confirmed identity differs from this registration. Sign in again.")
                db.execute("UPDATE registration SET subject=?, used=? WHERE client=?", (claims["sub"], time.time_ns(), client))
            self._session = session
            self._detail = ("ChatGPT plan access is connected." if PLAN_SCOPE in session.scopes else
                            "Signed in. Continue with ChatGPT again to grant permission to use your plan.")

    def access_token(self) -> str:
        with self._lock:
            s = self._session
            if not s or PLAN_SCOPE not in s.scopes:
                raise RuntimeError("Connect ChatGPT and allow Margin to use your plan.")
            if s.expires <= time.monotonic() + 30:
                try:
                    if not s.refresh:
                        raise _GrantExpired("ChatGPT authorization expired. Continue with ChatGPT again.")
                    response = _oauth_request(TOKEN, {"grant_type": "refresh_token", "client_id": s.client,
                                                      "refresh_token": s.refresh, "resource": RESOURCE})
                    # A successful rotation consumes the old refresh token. Fail closed if
                    # the replacement is malformed or its signed identity differs.
                    self._session = None
                    self._detail = "Reconnect ChatGPT to confirm your account."
                    if "id_token" in response:
                        claims = _identity(response["id_token"], s.client)
                        if claims["sub"] != s.subject:
                            raise RuntimeError(self._detail)
                    s = self._session = _session(response, s.client, s.account, s.subject, s)
                    self._detail = "ChatGPT plan access is connected."
                except _GrantExpired as exc:
                    self._session = None
                    self._detail = str(exc)
                    raise
                if PLAN_SCOPE not in s.scopes:
                    self._detail = "Grant Margin permission to use your ChatGPT plan again."
                    raise RuntimeError(self._detail)
            return s.token

    def sign_out(self):
        with self._lock:
            if self._pending:
                self._pending["stop"].set()
                self._pending = None
            s, self._session = self._session, None
            self._detail = "Signed out of ChatGPT."
            if s and s.refresh:
                fields = {"token": s.refresh, "token_type_hint": "refresh_token", "client_id": s.client}
                for attempt in range(2):
                    try:
                        _oauth_request(REVOKE, fields)
                        break
                    except RuntimeError:
                        if attempt == 0:
                            time.sleep(0.25)
                        else:
                            self._detail = ("Signed out locally. To confirm remote disconnection, "
                                            "remove Margin in ChatGPT Settings.")
            return self.status()

    def close(self):
        self.sign_out()
