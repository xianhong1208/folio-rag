"""Folio without MCP Gate (#106): any OIDC issuer, and named admin API keys.

Requirements under test:
- Signing keys are found through OIDC discovery (``{issuer}/.well-known/openid-configuration``
  -> ``jwks_uri``), with ``{issuer}/.well-known/jwks.json`` as the fallback (MCP Gate).
- RS256 and ES256 are accepted; ``none`` and HS* never (refused per token and at startup).
- Admin: the admin scope as before, or a configured role/group claim path.
- ``FOLIO_API_KEYS``: named keys, each an admin, folders owned by ``key:<name>``; work on
  REST, ``/mcp`` and the console; a key is never logged or returned.
- With keys only (no issuer), nothing names an authorization server.

The issuer is a real HTTP server on 127.0.0.1 (a thread) serving a Keycloak-shaped
discovery document and JWKS, so the verifiers fetch keys exactly as in production.
"""

from __future__ import annotations

import io
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from src.auth import api_keys as ak
from src.auth import console_session as cs

AUDIENCE = "http://127.0.0.1:5039/mcp"
KEY_OPS = "ops-" + "a1B2c3D4e5F6g7H8i9J0" * 2
KEY_CI = "ci-" + "Z9y8X7w6V5u4T3s2R1q0" * 2
CSRF = {"X-RAG-Console": "1", "Origin": "http://testserver"}


# -- a real issuer on localhost ------------------------------------------------------------------


class _Issuer:
    """Serves ``/realms/test/.well-known/openid-configuration`` (when ``discovery``) and the
    JWKS at a Keycloak-style path, or at MCP Gate's fixed path when there is no discovery."""

    def __init__(self, *, discovery: bool):
        self.rsa = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.ec = ec.generate_private_key(ec.SECP256R1())
        self.discovery = discovery
        self.requests: list[str] = []
        issuer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                issuer.requests.append(self.path)
                body = issuer.route(self.path)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.issuer = f"{self.base}/realms/test" if discovery else self.base
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def jwks(self):
        rsa_jwk = jwt.algorithms.RSAAlgorithm.to_jwk(self.rsa.public_key(), as_dict=True)
        ec_jwk = jwt.algorithms.ECAlgorithm.to_jwk(self.ec.public_key(), as_dict=True)
        return {"keys": [{**rsa_jwk, "kid": "rs", "alg": "RS256", "use": "sig"},
                         {**ec_jwk, "kid": "es", "alg": "ES256", "use": "sig"}]}

    def route(self, path):
        if self.discovery and path == "/realms/test/.well-known/openid-configuration":
            return {"issuer": self.issuer,
                    "jwks_uri": f"{self.issuer}/protocol/openid-connect/certs"}
        if self.discovery and path == "/realms/test/protocol/openid-connect/certs":
            return self.jwks()
        if not self.discovery and path == "/.well-known/jwks.json":
            return self.jwks()
        return None

    def token(self, *, alg="RS256", sub="alice", aud=AUDIENCE, scopes=("rag:read",), **extra):
        now = int(time.time())
        claims = {"iss": self.issuer, "aud": aud, "sub": sub, "iat": now, "exp": now + 600,
                  "jti": str(uuid.uuid4()), "scope": " ".join(scopes), **extra}
        key, kid = (self.ec, "es") if alg == "ES256" else (self.rsa, "rs")
        return jwt.encode(claims, key, algorithm=alg, headers={"kid": kid})

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def keycloak():
    srv = _Issuer(discovery=True)
    yield srv
    srv.close()


@pytest.fixture()
def gate_like():
    srv = _Issuer(discovery=False)
    yield srv
    srv.close()


@pytest.fixture()
def keys_env(monkeypatch):
    """FOLIO_API_KEYS with two keys, installed as at startup."""
    monkeypatch.setenv(ak.ENV_VAR, f"ops:{KEY_OPS}, ci:{KEY_CI}")
    ak.set_api_keys(ak.load_api_keys())
    yield
    ak.set_api_keys(None)


@pytest.fixture(autouse=True)
def _no_keys_leak():
    yield
    ak.set_api_keys(None)


def _config(issuer="", *, algorithms=None, admin_claim=None, admin_values=(), **auth):
    from src.config.model import ConsoleAuthConfig
    console = ConsoleAuthConfig(admin_claim=admin_claim, admin_values=list(admin_values))
    a = dict(enabled=True, issuer=issuer, audience=AUDIENCE, required_scopes=[],
             console=console, algorithms=algorithms or ["RS256", "ES256"])
    a.update(auth)
    return SimpleNamespace(auth=SimpleNamespace(**a),
                           server=SimpleNamespace(host="127.0.0.1", port=5039))


def _rest_verifier(cfg):
    from src.auth.mcp_gate_auth import FolioTokenVerifier, McpGateTokenVerifier, settings_from_config
    settings = settings_from_config(cfg)
    return FolioTokenVerifier(
        jwt_verifier=McpGateTokenVerifier(settings) if settings else None,
        api_keys=ak.get_api_keys())


async def _mcp_ok(cfg, token) -> bool:
    from src.auth.mcp_gate_auth import build_auth_provider
    provider = build_auth_provider(cfg)
    verifier = getattr(provider, "token_verifier", provider)
    return await verifier.verify_token(token) is not None


# -- discovery and algorithms ---------------------------------------------------------------------


async def test_keys_found_by_oidc_discovery_rest_and_mcp(keycloak):
    cfg = _config(keycloak.issuer)
    rs, es = keycloak.token(), keycloak.token(alg="ES256")
    v = _rest_verifier(cfg)
    assert (await v.verify(rs)).valid and (await v.verify(es)).valid
    assert await _mcp_ok(cfg, rs) and await _mcp_ok(cfg, es)
    assert "/realms/test/.well-known/openid-configuration" in keycloak.requests
    assert "/realms/test/protocol/openid-connect/certs" in keycloak.requests


async def test_without_discovery_falls_back_to_jwks_json(gate_like):
    cfg = _config(gate_like.issuer)
    token = gate_like.token()
    assert (await _rest_verifier(cfg).verify(token)).valid
    assert await _mcp_ok(cfg, token)
    assert "/.well-known/openid-configuration" in gate_like.requests  # asked first
    assert "/.well-known/jwks.json" in gate_like.requests


async def test_unreachable_issuer_is_retried_not_cached():
    from src.auth.mcp_gate_auth import AuthSettings
    from src.auth.jwks import JwksResolver
    r = JwksResolver(AuthSettings(issuer="http://idp.test", base_url="x", audience=AUDIENCE))
    with patch("src.auth.jwks.httpx.get", side_effect=httpx.ConnectError("down")):
        with pytest.raises(jwt.PyJWKClientConnectionError):
            r.resolve()
    doc = httpx.Response(200, json={"jwks_uri": "http://idp.test/certs"})
    with patch("src.auth.jwks.httpx.get", return_value=doc):
        assert r.resolve() == "http://idp.test/certs"


async def test_rest_reports_an_unreachable_issuer_as_jwks_unavailable():
    from src.auth.mcp_gate_auth import AuthSettings, McpGateTokenVerifier
    v = McpGateTokenVerifier(AuthSettings(issuer="http://idp.test", base_url="x", audience=AUDIENCE))
    with patch("src.auth.jwks.httpx.get", side_effect=httpx.ConnectError("down")):
        result = await v.verify(jwt.encode({"sub": "a"}, "x" * 32, algorithm="HS256"))
    assert not result.valid and result.error_code == "jwks_unavailable"


async def test_hs256_and_none_tokens_are_refused(keycloak):
    cfg = _config(keycloak.issuer)
    now = int(time.time())
    claims = {"iss": keycloak.issuer, "aud": AUDIENCE, "sub": "mallory", "exp": now + 600,
              "jti": "j", "scope": "rag:admin"}
    hs = jwt.encode(claims, "shared-secret-shared-secret-32ch", algorithm="HS256",
                    headers={"kid": "rs"})
    none = jwt.encode(claims, None, algorithm="none", headers={"kid": "rs"})
    v = _rest_verifier(cfg)
    for token in (hs, none):
        assert not (await v.verify(token)).valid
        assert not await _mcp_ok(cfg, token)


async def test_an_algorithm_left_out_of_the_list_is_refused(keycloak):
    cfg = _config(keycloak.issuer, algorithms=["RS256"])
    es = keycloak.token(alg="ES256")
    assert not (await _rest_verifier(cfg).verify(es)).valid
    assert not await _mcp_ok(cfg, es)
    assert await _mcp_ok(cfg, keycloak.token())


@pytest.mark.parametrize("algs", [["HS256"], ["RS256", "none"], ["HS512"], []])
def test_symmetric_or_none_algorithms_refuse_startup(algs):
    from src.auth.mcp_gate_auth import settings_from_config
    cfg = _config("http://idp.test", algorithms=None)
    cfg.auth.algorithms = algs or [" "]
    with pytest.raises(RuntimeError, match="auth.algorithms"):
        settings_from_config(cfg)


async def test_issuer_with_a_trailing_slash_is_the_same_issuer(keycloak):
    """Auth0 writes iss with a trailing slash; Folio stores the issuer without one."""
    cfg = _config(keycloak.issuer + "/")
    for iss in (keycloak.issuer, keycloak.issuer + "/"):
        token = keycloak.token(iss=iss)
        assert (await _rest_verifier(cfg).verify(token)).valid
        assert await _mcp_ok(cfg, token)
    other = keycloak.token(iss=keycloak.issuer + "/other")
    assert (await _rest_verifier(cfg).verify(other)).error_code == "wrong_issuer"
    assert not await _mcp_ok(cfg, other)


async def test_wrong_audience_is_refused(keycloak):
    cfg = _config(keycloak.issuer)
    token = keycloak.token(aud="account")  # Keycloak's default without an audience mapper
    result = await _rest_verifier(cfg).verify(token)
    assert not result.valid and result.error_code == "wrong_audience"
    assert not await _mcp_ok(cfg, token)


def test_protected_resource_metadata_names_the_issuer(keycloak):
    from src.auth.mcp_gate_auth import build_auth_provider
    provider = build_auth_provider(_config(keycloak.issuer))
    assert [str(a) for a in provider.authorization_servers] == [keycloak.issuer]


# -- admin by role claim --------------------------------------------------------------------------


def _console(cfg, tmp_path):
    from src.api.router.console_session import router
    auth = cs.build_console_auth(cfg, verifier=_rest_verifier(cfg), secret_path=tmp_path / "s")
    cs.set_console_auth(auth)
    app = FastAPI()
    app.include_router(router)

    @app.get("/probe")
    async def probe(ident=Depends(cs.require_console_session)):
        return {**ident.public_view(), "owner": ident.owner_key}

    @app.post("/admin-only")
    async def admin_only(ident=Depends(cs.require_console_admin)):
        return {"ok": True}
    return TestClient(app)


def _sign_in(client, token):
    return client.post("/api/console/session", json={"token": token}, headers=CSRF)


@pytest.mark.parametrize("claims,admin", [
    ({"realm_access": {"roles": ["offline_access", "folio-admin"]}}, True),
    ({"realm_access": {"roles": ["offline_access"]}}, False),
    ({"realm_access": {"roles": "folio-admin"}}, True),
    ({}, False),
])
def test_admin_from_a_role_claim_path(keycloak, tmp_path, claims, admin):
    cfg = _config(keycloak.issuer, admin_claim="realm_access.roles", admin_values=["folio-admin"])
    c = _console(cfg, tmp_path)
    try:
        assert _sign_in(c, keycloak.token(**claims)).status_code == 200
        assert c.get("/probe").json()["is_admin"] is admin  # kept by the session cookie
        assert c.post("/admin-only", headers=CSRF).status_code == (200 if admin else 403)
    finally:
        cs.set_console_auth(None)


def test_a_claim_named_like_a_url_is_read_whole(keycloak, tmp_path):
    cfg = _config(keycloak.issuer, admin_claim="https://folio.example/roles", admin_values=["admin"])
    c = _console(cfg, tmp_path)
    try:
        _sign_in(c, keycloak.token(**{"https://folio.example/roles": ["admin"]}))
        assert c.get("/probe").json()["is_admin"] is True
    finally:
        cs.set_console_auth(None)


def test_role_claim_is_ignored_unless_configured(keycloak, tmp_path):
    c = _console(_config(keycloak.issuer), tmp_path)
    try:
        _sign_in(c, keycloak.token(realm_access={"roles": ["folio-admin"]}))
        assert c.get("/probe").json()["is_admin"] is False
    finally:
        cs.set_console_auth(None)


def test_admin_scope_still_makes_an_admin_with_a_claim_configured(keycloak, tmp_path):
    cfg = _config(keycloak.issuer, admin_claim="realm_access.roles", admin_values=["folio-admin"])
    c = _console(cfg, tmp_path)
    try:
        _sign_in(c, keycloak.token(scopes=("rag:admin",)))
        assert c.get("/probe").json()["is_admin"] is True
    finally:
        cs.set_console_auth(None)


def test_admin_claim_without_values_refuses_startup(tmp_path):
    with pytest.raises(RuntimeError, match="admin_values"):
        cs.build_console_auth(_config("http://idp.test", admin_claim="roles"),
                              secret_path=tmp_path / "s")


# -- API keys: parsing and startup ----------------------------------------------------------------


@pytest.mark.parametrize("raw", [
    "ops",                                   # no key
    f":{KEY_OPS}",                           # no name
    "ops:short",                             # too short
    f"bad name:{KEY_OPS}",                   # name with a space
    f"ops:{KEY_OPS},ops:{KEY_CI}",           # name twice
    f"ops:{KEY_OPS},ci:{KEY_OPS}",           # same key twice
])
def test_bad_api_keys_refuse_startup_without_echoing_a_key(raw):
    with pytest.raises(RuntimeError) as e:
        ak.parse_api_keys(raw)
    assert KEY_OPS not in str(e.value) and KEY_CI not in str(e.value)


def test_only_the_exact_key_matches():
    keys = ak.parse_api_keys(f"ops:{KEY_OPS},ci:{KEY_CI}")
    assert keys.match(KEY_OPS) == "ops" and keys.match(KEY_CI) == "ci"
    import secrets
    near = [KEY_OPS[:-1], KEY_OPS + "x", KEY_OPS.upper(), " " + KEY_OPS, "", None]
    assert all(keys.match(t) is None for t in near)
    # Enough random values that a check on part of the key would let some through.
    assert not any(keys.match(secrets.token_urlsafe(32)) for _ in range(3000))


def test_no_issuer_and_no_keys_refuses_startup(monkeypatch):
    from src.auth.mcp_gate_auth import settings_from_config
    monkeypatch.delenv(ak.ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match="FOLIO_API_KEYS"):
        settings_from_config(_config(""))


def test_keys_only_names_no_authorization_server(keys_env):
    from fastmcp.server.auth import RemoteAuthProvider
    from src.auth.mcp_gate_auth import build_auth_provider, settings_from_config
    cfg = _config("")
    assert settings_from_config(cfg) is None  # no OAuth discovery router either (app.py)
    assert not isinstance(build_auth_provider(cfg), RemoteAuthProvider)


def test_keys_only_init_registers_a_working_verifier(keys_env, tmp_path):
    from src.auth import dependencies, init_auth
    with patch.object(cs, "default_secret_path", lambda: tmp_path / "s"):
        init_auth.initialize_auth_system(_config(""))
    try:
        import asyncio
        v = dependencies.get_token_verifier()
        assert asyncio.run(v.verify(KEY_CI)).api_key == "ci"
        assert not asyncio.run(v.verify(KEY_CI[:-1])).valid
    finally:
        dependencies.set_token_verifier(None)
        cs.set_console_auth(None)


# -- API keys: REST, /mcp, console ----------------------------------------------------------------


def _rest_app(cfg):
    from src.api.dependencies.auth import extract_token
    from src.auth.dependencies import authenticate_request, set_token_verifier
    set_token_verifier(_rest_verifier(cfg))
    app = FastAPI()

    @app.get("/owner", dependencies=[Depends(authenticate_request)])
    async def owner(key: str = Depends(extract_token)):
        return {"owner": key}
    return TestClient(app)


def test_api_key_on_rest_owns_as_key_name(keys_env, keycloak):
    from src.auth.dependencies import set_token_verifier
    c = _rest_app(_config(keycloak.issuer))  # keys next to an OIDC issuer
    try:
        assert c.get("/owner", headers={"Authorization": f"Bearer {KEY_OPS}"}).json() == {"owner": "key:ops"}
        assert c.get("/owner", headers={"Authorization": f"Bearer {KEY_CI}"}).json() == {"owner": "key:ci"}
        # A person whose sub is "ops" is someone else.
        person = c.get("/owner", headers={"Authorization": f"Bearer {keycloak.token(sub='ops')}"})
        assert person.json() == {"owner": "sub:ops"}
        r = c.get("/owner", headers={"Authorization": f"Bearer {KEY_OPS}x"})
        assert r.status_code == 401
    finally:
        set_token_verifier(None)


def test_wrong_key_with_keys_only_is_401(keys_env):
    from src.auth.dependencies import set_token_verifier
    c = _rest_app(_config(""))
    try:
        r = c.get("/owner", headers={"Authorization": "Bearer " + "x" * 40})
        assert r.status_code == 401
        assert c.get("/owner", headers={"Authorization": f"Bearer {KEY_OPS}"}).status_code == 200
    finally:
        set_token_verifier(None)


def test_folders_of_a_key_and_of_a_person_are_apart(keys_env):
    import asyncio

    from src.api.dependencies.auth import get_folder_by_id
    from src.domain.exceptions import FolderNotFoundError
    folders = {1: SimpleNamespace(id=1, name="docs", user_token="key:ops"),
               2: SimpleNamespace(id=2, name="docs", user_token="sub:ops")}
    with patch("db.cached_folderdb.CachedFolderDB.get_by_id", side_effect=folders.get):
        assert asyncio.run(get_folder_by_id(1, token="key:ops")).id == 1
        assert asyncio.run(get_folder_by_id(2, token="sub:ops")).id == 2
        with pytest.raises(FolderNotFoundError):
            asyncio.run(get_folder_by_id(2, token="key:ops"))
        with pytest.raises(FolderNotFoundError):
            asyncio.run(get_folder_by_id(1, token="sub:ops"))


def test_key_folders_get_their_own_storage_directory():
    from src.storage.file_storage import owner_dir_name
    assert owner_dir_name("key:ops") == "key_ops"
    assert owner_dir_name("sub:ops") == "sub_ops"


def test_a_key_identity_owns_only_its_own_folders():
    ident = cs.ConsoleIdentity(mode="token", via="cookie", api_key="ops", is_admin=True)
    assert ident.owns("key:ops")
    assert not ident.owns("sub:ops") and not ident.owns("key:ci") and not ident.owns(None)
    assert ident.token_owner is None  # nothing to claim


def test_a_key_session_survives_a_stale_revocation_feed(keys_env, tmp_path, keycloak):
    """Keys are not MCP Gate tokens: a closed, stale revocation feed (which refuses every
    token) does not sign a key out, while it does refuse a token session."""
    from src.auth import revocation as rv
    c = _console(_config(""), tmp_path)
    stale = SimpleNamespace(check=lambda jti: rv.UNAVAILABLE)
    try:
        assert _sign_in(c, KEY_OPS).status_code == 200
        with patch.object(rv, "_revocation", stale):
            assert c.get("/probe").status_code == 200
    finally:
        cs.set_console_auth(None)
    c = _console(_config(keycloak.issuer), tmp_path)
    try:
        assert _sign_in(c, keycloak.token()).status_code == 200
        with patch.object(rv, "_revocation", stale):
            assert c.get("/probe").status_code == 503
    finally:
        cs.set_console_auth(None)


async def test_api_key_on_mcp_owns_as_key_name(keys_env, keycloak):
    from fastmcp import FastMCP
    from src.auth.mcp_gate_auth import build_auth_provider
    from src.fastmcp_tools.acl import extract_token
    mcp = FastMCP(name="t", auth=build_auth_provider(_config(keycloak.issuer)))

    @mcp.tool
    def whoami() -> str:
        return extract_token()

    app = mcp.http_app(transport="http", stateless_http=True, json_response=True)
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "whoami", "arguments": {}}}
    hdr = {"Accept": "application/json, text/event-stream"}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://127.0.0.1:5039") as c:
            ok = await c.post("/mcp", json=call, headers={**hdr, "Authorization": f"Bearer {KEY_OPS}"})
            person = await c.post("/mcp", json=call,
                                  headers={**hdr, "Authorization": f"Bearer {keycloak.token(sub='ops')}"})
            bad = await c.post("/mcp", json=call, headers={**hdr, "Authorization": f"Bearer {KEY_OPS}x"})
    assert ok.status_code == 200, ok.text
    assert ok.json()["result"]["content"][0]["text"] == "key:ops"
    assert person.json()["result"]["content"][0]["text"] == "sub:ops"
    assert bad.status_code == 401


def test_api_key_signs_in_to_the_console_as_admin(keys_env, tmp_path):
    c = _console(_config(""), tmp_path)
    try:
        r = _sign_in(c, KEY_OPS)
        assert r.status_code == 200
        assert KEY_OPS not in r.text and KEY_OPS not in str(r.cookies.get(cs.COOKIE_NAME))
        me = c.get("/probe").json()
        assert me["api_key"] == "ops" and me["is_admin"] is True and me["owner"] == "key:ops"
        assert c.post("/admin-only", headers=CSRF).status_code == 200
        bearer = TestClient(c.app).get("/probe", headers={"Authorization": f"Bearer {KEY_CI}"})
        assert bearer.json()["owner"] == "key:ci"
        bad = _sign_in(TestClient(c.app), "y" * 40)
        assert bad.status_code == 401 and bad.json()["detail"]["error"] == "invalid_api_key"
    finally:
        cs.set_console_auth(None)


def test_with_an_issuer_too_a_wrong_key_is_named_a_wrong_key(keys_env, keycloak, tmp_path):
    c = _console(_config(keycloak.issuer), tmp_path)
    try:
        bad = _sign_in(c, "y" * 40)
        assert bad.status_code == 401 and bad.json()["detail"]["error"] == "invalid_api_key"
        jwt_like = _sign_in(c, "a.b.c")
        assert jwt_like.status_code == 401 and jwt_like.json()["detail"]["error"] == "malformed_token"
        assert _sign_in(c, keycloak.token()).status_code == 200
    finally:
        cs.set_console_auth(None)


def test_replacing_or_removing_a_key_ends_its_console_sessions(keys_env, tmp_path, monkeypatch):
    c = _console(_config(""), tmp_path)
    try:
        assert _sign_in(c, KEY_OPS).status_code == 200
        assert c.get("/probe").status_code == 200
        monkeypatch.setenv(ak.ENV_VAR, f"ops:{KEY_CI}")  # same name, new key
        ak.set_api_keys(ak.load_api_keys())
        assert c.get("/probe").status_code == 401
        monkeypatch.setenv(ak.ENV_VAR, f"ci:{KEY_CI}")  # removed
        ak.set_api_keys(ak.load_api_keys())
        assert c.get("/probe").status_code == 401
    finally:
        cs.set_console_auth(None)


def test_a_key_is_never_logged(keys_env, tmp_path):
    from src.auth.dependencies import set_token_verifier
    buf = io.StringIO()
    sink = logger.add(buf, level="DEBUG")
    try:
        rest = _rest_app(_config(""))
        rest.get("/owner", headers={"Authorization": f"Bearer {KEY_OPS}"})
        rest.get("/owner", headers={"Authorization": f"Bearer {KEY_OPS[:-1]}"})  # mistyped
        console = _console(_config(""), tmp_path)
        _sign_in(console, KEY_OPS)
        console.get("/probe")
    finally:
        logger.remove(sink)
        set_token_verifier(None)
        cs.set_console_auth(None)
    text = buf.getvalue()
    assert "key:ops" in text  # the name is how a key shows up
    assert KEY_OPS[:8] not in text and KEY_OPS[-12:] not in text
