"""MCP Gate tool approvals and access rules on /mcp (auth.tool_policy, src/fastmcp_tools/tool_policy.py).

Pins: the vendored middleware (src/fastmcp_tools/mcp_gate_hooks.py) reproduces MCP Gate's golden vectors
for the tool hash and the access evaluator; the setting is off by default and then adds nothing to the MCP
server; when on, a tool is listed and callable only once its definition is approved, every folder tool is
pinned and ruled as the one template ``Folio.folder`` (so one approval covers every folder whatever the
caller's folder notes, and no folder name reaches MCP Gate), a deny rule hides a tool from the token it names
only, a tool needing a scope is listed but its call is refused naming the scope (HTTP 403 insufficient_scope
from the step-up gate), MCP Gate's probe tokens see what Folio pins, and a misconfiguration stops startup.
Tool call reports and quotas (MCP Gate 1.7): every call is reported with folder tools as ``Folio.folder``
(no folder name in what is posted, on any recording path), a quota on ``Folio.folder`` counts every folder
tool, an MCP Gate without ``/oauth/calls`` does not disturb calls, and the reports are sent at shutdown.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from src.config.model import ToolPolicyConfig
from src.fastmcp_tools import mcp_gate_hooks as hooks
from src.fastmcp_tools import tool_policy as TP
from src.fastmcp_tools.dynamic_tool_manager import (DynamicToolManager, build_folder_tool,
                                                     folder_tool_template)

FIXTURES = Path(__file__).parent / "fixtures" / "mcp_gate"
GATE = "http://gate.test"
AUDIENCE = "http://127.0.0.1:5039/mcp"
ALICE = {"sub": "alice", "client_id": "mcp-gate-console", "jti": "pat-a", "scope": ""}
BOB = {"sub": "bob", "client_id": "mcp-gate-console", "jti": "pat-b", "scope": ""}
PROBE = {"sub": "mcp-gate-scanner", "client_id": "mcp-gate-scanner", "jti": "p", "mcp_gate_probe": True}


# -- the vendored file reproduces MCP Gate's golden vectors ------------------------------------------------

def test_vendored_hash_reproduces_mcp_gate_vectors():
    data = json.loads((FIXTURES / "tool_hash_vectors.json").read_text(encoding="utf-8"))
    assert data["version"] == hooks.HASH_VERSION
    for vector in data["vectors"]:
        assert hooks.canonical_json(vector["tool"]) == vector["canonical"], vector["label"]
        assert hooks.tool_hash(vector["tool"]) == vector["sha256"], vector["label"]


def test_vendored_evaluator_reproduces_mcp_gate_vectors():
    data = json.loads((FIXTURES / "tool_policy_vectors.json").read_text(encoding="utf-8"))
    assert data["rules_version"] == hooks.RULES_VERSION
    assert len(data["vectors"]) > 20
    for v in data["vectors"]:
        got = hooks.evaluate_access(v["policy"], v["token"], v["tool"], approved=v["approved"], now=v["now"])
        assert got == v["expect"], v["label"]


def test_vendored_file_names_its_source():
    head = (Path(TP.__file__).parent / "mcp_gate_hooks.py").read_text(encoding="utf-8").splitlines()[0]
    assert "examples/mcp_gate_hooks.py" in head and "e849cb3" in head


# -- settings ------------------------------------------------------------------------------------------

def _config(*, enabled=True, auth=True, client_id="rs-client", secret="s3cret", fail_mode="closed"):
    return SimpleNamespace(auth=SimpleNamespace(
        enabled=auth,
        revocation=SimpleNamespace(client_id=client_id, client_secret=secret),
        tool_policy=ToolPolicyConfig(enabled=enabled, poll_interval_sec=20, fail_mode=fail_mode)))


REFS = {"auth.revocation.client_secret": "FOLIO_REVOCATION_CLIENT_SECRET"}


def _settings(config, **kw):
    args = dict(mcp_gate_url=GATE + "/", audience=AUDIENCE, storage_root="/srv/storage", env_refs=REFS)
    args.update(kw)
    return TP.build_tool_policy_settings(config, **args)


def test_off_by_default():
    assert ToolPolicyConfig().enabled is False
    assert ToolPolicyConfig().fail_mode == "closed"
    assert _settings(_config(enabled=False)) is None


def test_ignored_when_authentication_is_off():
    assert _settings(_config(auth=False)) is None
    assert _settings(_config(), mcp_gate_url=None, audience=None) is None


def test_resolved_settings_reuse_the_revocation_client():
    s = _settings(_config(fail_mode="open"))
    assert (s.mcp_gate_url, s.audience, s.client_id, s.client_secret) == (GATE, AUDIENCE, "rs-client", "s3cret")
    assert s.poll_interval == 20 and s.fail_open is True
    assert s.cache_file == "/srv/storage/.mcp_gate_policy.json"
    assert "s3cret" not in repr(s)
    assert _settings(_config()).fail_open is False


@pytest.mark.parametrize("client_id, secret", [("", "s"), ("c", ""), (None, None)])
def test_enabled_without_a_client_stops_startup(client_id, secret):
    with pytest.raises(RuntimeError, match="client_id / client_secret are empty"):
        _settings(_config(client_id=client_id, secret=secret))


def test_a_literal_secret_stops_startup():
    with pytest.raises(RuntimeError, match="ENV_VAR"):
        _settings(_config(), env_refs={})


def test_off_adds_nothing_to_the_mcp_server():
    mcp = FastMCP("t")
    before = list(mcp.middleware)
    assert TP.install_tool_policy(mcp, None) is None
    assert list(mcp.middleware) == before
    assert TP.get_tool_pinning() is None and TP.tool_policy_status() is None
    assert TP.get_tool_audit() is None


def test_backup_restore_does_not_count_the_policy_cache_as_data(tmp_path):
    from src.backup.service import _storage_in_use
    (tmp_path / TP.CACHE_FILE_NAME).write_text("{}")
    assert _storage_in_use(tmp_path) == []


# -- enforcement through a real FastMCP server --------------------------------------------------------------

class FakeGate:
    """MCP Gate's /oauth/policy (format 2) and /oauth/tool-report for one server."""

    def __init__(self):
        self.approved: set = set()
        self.rules: list = []
        self.tool_scopes: dict = {}
        self.reports: list = []
        self.polls: list = []
        self.quotas: list = []
        self.calls: list = []          # the calls reported to /oauth/calls
        self.call_forms: list = []     # every form posted there, as sent
        self.calls_status = 200        # 404: an MCP Gate older than 1.7

    def handler(self, request: httpx.Request) -> httpx.Response:
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert form["client_id"] == "rs-client" and form["client_secret"] == "s3cret"
        if request.url.path == "/oauth/policy":
            self.polls.append(form)
            return httpx.Response(200, json={
                "format": 2, "hash_version": 1, "audience": AUDIENCE, "service_id": "1",
                "tools": {"approved": sorted(self.approved), "pending": [], "rejected": []},
                "rules_version": 1, "unscoped_tools": "allow", "tool_scopes": self.tool_scopes,
                "rules": self.rules, "quotas_version": 1, "quotas": self.quotas,
                "unchanged": False, "etag": "e", "now": 0})
        if request.url.path == "/oauth/calls":
            self.call_forms.append(request.content.decode())
            if self.calls_status != 200:
                return httpx.Response(self.calls_status, json={"error": "not_found"})
            self.calls.extend(json.loads(form["calls"]))
            return httpx.Response(200, json={"recorded": len(json.loads(form["calls"])), "unknown": []})
        if request.url.path == "/oauth/tool-report":
            tools = json.loads(form["tools"])
            self.reports.extend(tools)
            return httpx.Response(200, json={"recorded": [
                {"name": t["name"], "hash": t["hash"], "state": "pending", "new": True} for t in tools],
                "invalid": [], "hash_mismatch": []})
        return httpx.Response(404)


class NotesFastMCP(FastMCP):
    """Stands in for AuthFilteredFastMCP: folder tools listed with the caller's own folder notes, folio_find
    with the caller's own vocabulary."""

    notes = "Alice's notes"

    async def list_tools(self, *, run_middleware: bool = True):
        tools = await super().list_tools(run_middleware=run_middleware)
        if not run_middleware:
            tools = [t.model_copy(update={"description": f"{t.description}\n\nFolder notes: {self.notes}"})
                     if t.name.startswith("Folio_") or t.name == "folio_find" else t for t in tools]
        return tools


async def _query(**kwargs):
    return [{"folder": kwargs["folder_name"], "mode": kwargs["mode"]}]


def _digest(tool) -> str:
    return hooks.tool_hash(hooks.mcp_tool_dict(tool))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from src.fastmcp_tools import find_tool as FT

    mcp = NotesFastMCP("t")
    DynamicToolManager._instance = None
    manager = DynamicToolManager.initialize(mcp)
    monkeypatch.setattr(DynamicToolManager, "_registered_tools", {})
    for folder in ("docs", "manuals"):
        tool = build_folder_tool(folder, f"Folio_{folder}", _query)
        mcp.add_tool(tool)
        manager._registered_tools[tool.name] = tool.fn
    FT.register_find_tool(mcp)

    gate = FakeGate()
    settings = TP.ToolPolicySettings(mcp_gate_url=GATE, audience=AUDIENCE, client_id="rs-client",
                                     client_secret="s3cret", poll_interval=3600,
                                     cache_file=str(tmp_path / TP.CACHE_FILE_NAME))
    client = TP.FeedClient(settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(gate.handler)))
    step_up = TP.install_tool_policy(mcp, settings)
    pinning = TP.get_tool_pinning()
    pinning.verifier = client
    audit = TP.get_tool_audit()
    audit.verifier = client
    caller = {"claims": dict(ALICE)}
    monkeypatch.setattr(hooks.MCPGateToolPinning, "_token_claims", staticmethod(lambda: caller["claims"]))
    yield SimpleNamespace(mcp=mcp, gate=gate, pinning=pinning, audit=audit, caller=caller, step_up=step_up,
                          template=folder_tool_template(), find=FT.FIND_TOOL_NAME, client=client)
    TP.install_tool_policy(FastMCP("x"), None)
    DynamicToolManager._instance = None


async def _names(env, claims=ALICE):
    env.caller["claims"] = dict(claims)
    async with Client(env.mcp) as c:
        return sorted(t.name for t in await c.list_tools())


async def _approve_all(env):
    find = await env.mcp.get_tool(env.find)
    env.gate.approved = {_digest(find), _digest(env.template)}
    await env.pinning.poll_policy()


async def test_nothing_is_listed_until_approved_and_unknown_definitions_are_reported(env):
    assert await _names(env) == []
    await env.pinning.flush_reports()
    reported = {t["name"]: t for t in env.gate.reports}
    # Folio reports what its code defines: the folder template and folio_find, no folder name or notes
    assert set(reported) == {"Folio.folder", env.find}
    assert reported["Folio.folder"]["hash"] == _digest(env.template)
    assert "docs" not in json.dumps(env.gate.reports) and "notes" not in json.dumps(env.gate.reports)
    assert env.gate.polls and env.gate.polls[0]["features"] == "rules1 quotas1"


async def test_one_approval_covers_every_folder_whatever_the_callers_notes(env):
    await _approve_all(env)
    assert await _names(env) == ["Folio_docs", "Folio_manuals", env.find]
    env.mcp.notes = "Bob's very different notes"
    assert await _names(env, BOB) == ["Folio_docs", "Folio_manuals", env.find]
    async with Client(env.mcp) as c:
        listed = {t.name: t for t in await c.list_tools()}
        assert "Bob's very different notes" in listed["Folio_docs"].description  # caller's text kept
        result = await c.call_tool("Folio_docs", {"query": "q"})
    assert "docs" in str(result.content)


async def test_unapproved_folder_template_hides_and_refuses_every_folder_tool(env):
    find = await env.mcp.get_tool(env.find)
    env.gate.approved = {_digest(find)}
    await env.pinning.poll_policy()
    assert await _names(env) == [env.find]
    async with Client(env.mcp) as c:
        with pytest.raises(ToolError, match="not available"):
            await c.call_tool("Folio_docs", {"query": "q"})


async def test_a_changed_folder_tool_definition_is_hidden_until_approved(env, monkeypatch):
    await _approve_all(env)
    changed = build_folder_tool("{folder}", "Folio.folder", _query).model_copy(
        update={"description": "a new description shipped by an upgrade"})
    monkeypatch.setattr(env.pinning, "_template", changed)
    assert await _names(env) == [env.find]
    env.gate.approved.add(_digest(changed))
    await env.pinning.poll_policy()
    assert await _names(env) == ["Folio_docs", "Folio_manuals", env.find]


async def test_a_deny_rule_hides_from_the_person_it_names_only(env):
    await _approve_all(env)
    env.gate.rules = [{"id": "r1", "effect": "deny", "subject": {"kind": "user", "id": "alice"},
                       "tools": ["Folio.folder"], "expires_at": None}]
    await env.pinning.poll_policy()
    assert await _names(env, ALICE) == [env.find]
    assert await _names(env, BOB) == ["Folio_docs", "Folio_manuals", env.find]
    env.caller["claims"] = dict(ALICE)
    async with Client(env.mcp) as c:
        with pytest.raises(ToolError, match="not available"):
            await c.call_tool("Folio_manuals", {"query": "q"})


async def test_a_tool_needing_a_scope_is_listed_and_its_call_names_the_scope(env):
    await _approve_all(env)
    env.gate.tool_scopes = {env.find: {"any_of": ["rag:find"], "challenge": "rag:find"}}
    await env.pinning.poll_policy()
    assert env.find in await _names(env)
    async with Client(env.mcp) as c:
        with pytest.raises(ToolError, match="requires the scope 'rag:find'"):
            await c.call_tool(env.find, {})


async def test_probe_tokens_see_what_folio_pins(env):
    names = await _names(env, PROBE)
    assert names == ["Folio.folder", env.find]
    env.caller["claims"] = dict(PROBE)
    async with Client(env.mcp) as c:
        listed = {t.name: t for t in await c.list_tools()}
    find = await env.mcp.get_tool(env.find)
    assert listed[env.find].description == find.description  # registered, not a caller's vocabulary


async def test_policy_is_cached_with_mode_600_and_used_after_a_restart(env, tmp_path):
    await _approve_all(env)
    cache = tmp_path / TP.CACHE_FILE_NAME
    assert cache.stat().st_mode & 0o777 == 0o600
    restarted = TP.FolioToolPinning(env.pinning.verifier, server=env.mcp, cache_file=str(cache))
    assert restarted.state == "cache" and restarted.is_allowed(_digest(env.template))


async def test_health_reports_closed_as_degraded(env):
    assert TP.tool_policy_status()["state"] == "closed"
    assert TP.tool_policy_status()["status"] == "degraded"
    await _approve_all(env)
    status = TP.tool_policy_status()
    assert (status["status"], status["state"], status["approved_definitions"], status["access_rules"]) == \
        ("healthy", "feed", 2, 0)


def test_step_up_gate_answers_403_insufficient_scope(env, rsa_key, tokens):
    """The ASGI gate in front of FastMCP's HTTP handler (as app.py mounts it)."""
    import asyncio

    from cryptography.hazmat.primitives import serialization
    from fastmcp.server.auth import RemoteAuthProvider
    from fastmcp.server.auth.providers.jwt import JWTVerifier
    from starlette.testclient import TestClient

    from tests.conftest import AUDIENCE as AUD, ISSUER

    pem = rsa_key.public_key().public_bytes(serialization.Encoding.PEM,
                                            serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    env.mcp.auth = RemoteAuthProvider(token_verifier=JWTVerifier(public_key=pem, issuer=ISSUER, audience=AUD),
                                      authorization_servers=[ISSUER], base_url="http://127.0.0.1:5039")
    env.gate.tool_scopes = {"Folio.folder": {"any_of": ["rag:read"], "challenge": "rag:read"}}
    asyncio.run(_approve_all(env))
    app = env.mcp.http_app(transport="http", middleware=env.step_up)
    body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "Folio_docs", "arguments": {}}}
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    with TestClient(app) as http:
        r = http.post("/mcp", json=body, headers={**headers, "Authorization": "Bearer " + tokens.make(scopes=())})
        ok = http.post("/mcp", json=body,
                       headers={**headers, "Authorization": "Bearer " + tokens.make(scopes=("rag:read",))})
    assert r.status_code == 403
    # the refusal is reported by the step-up gate itself, under the template's name
    asyncio.run(env.audit.flush())
    assert [(c["tool"], c["outcome"], c.get("reason")) for c in env.gate.calls][0] == \
        ("Folio.folder", "denied", "missing_scope")
    assert "docs" not in "".join(env.gate.call_forms)
    assert 'error="insufficient_scope"' in r.headers["www-authenticate"]
    assert 'scope="rag:read"' in r.headers["www-authenticate"]
    assert r.json()["id"] == 7 and r.json()["error"]["data"]["scope"] == "rag:read"
    assert ok.status_code != 403  # passed on to FastMCP


# -- tool call reports and quotas (MCP Gate 1.7) --------------------------------------------------------

def test_the_audit_runs_first_and_the_step_up_gate_records_through_it(env):
    assert env.mcp.middleware[0] is env.audit
    assert env.mcp.middleware.index(env.audit) < env.mcp.middleware.index(env.pinning)
    assert env.step_up[0].kwargs["audit"] is env.audit


async def _call(env, name, claims=ALICE):
    env.caller["claims"] = dict(claims)
    async with Client(env.mcp) as c:
        return await c.call_tool(name, {"query": "q"} if name.startswith("Folio_") else {})


async def test_calls_are_reported_with_folder_tools_as_the_template_and_no_folder_name(env):
    await _approve_all(env)
    await _call(env, "Folio_docs")
    await _call(env, "Folio_manuals", BOB)
    await _call(env, env.find)
    with pytest.raises(ToolError):
        await _call(env, "Folio_payroll_secrets")  # no such folder: the caller's own text, not reported either
    env.gate.approved = {_digest(await env.mcp.get_tool(env.find))}
    await env.pinning.poll_policy()
    with pytest.raises(ToolError, match="not available"):
        await _call(env, "Folio_docs")  # refused by pinning: still reported, as the template
    await env.audit.flush()
    got = [(c["tool"], c["jti"], c["outcome"], c.get("reason")) for c in env.gate.calls]
    assert got == [("Folio.folder", "pat-a", "ok", None), ("Folio.folder", "pat-b", "ok", None),
                   (env.find, "pat-a", "ok", None), ("Folio.folder", "pat-a", "not_found", None),
                   ("Folio.folder", "pat-a", "denied", "not_approved")]
    posted = "".join(env.gate.call_forms)
    for folder in ("docs", "manuals", "payroll", "Folio_"):
        assert folder not in posted


def _quota(tool, per_minute):
    return {"id": f"q-{tool}", "subject": {"kind": "everyone"}, "tools": [tool], "per_minute": per_minute,
            "per_day": None}


async def test_a_quota_on_the_folder_template_counts_every_folder_tool(env):
    await _approve_all(env)
    env.gate.quotas = [_quota("Folio.folder", 2)]
    await env.pinning.poll_policy()
    await _call(env, "Folio_docs")
    await _call(env, "Folio_manuals")
    with pytest.raises(ToolError, match="Quota reached"):
        await _call(env, "Folio_docs")
    await _call(env, env.find)  # another tool: not limited
    await env.audit.flush()
    assert [(c["tool"], c["outcome"], c.get("reason")) for c in env.gate.calls][2:] == \
        [("Folio.folder", "denied", "quota_exceeded"), (env.find, "ok", None)]


async def test_a_quota_on_another_tool_leaves_folder_tools_alone(env):
    await _approve_all(env)
    env.gate.quotas = [_quota(env.find, 1)]
    await env.pinning.poll_policy()
    for _ in range(3):
        await _call(env, "Folio_docs")
    await _call(env, env.find)
    with pytest.raises(ToolError, match="Quota reached"):
        await _call(env, env.find)


async def test_an_mcp_gate_older_than_1_7_does_not_disturb_calls(env, caplog):
    await _approve_all(env)
    env.gate.calls_status = 404
    with caplog.at_level(logging.WARNING, logger="mcp_gate_hooks"):
        for _ in range(3):
            result = await _call(env, "Folio_docs")
            assert "docs" in str(result.content)
            await env.audit.flush()
    assert len(env.gate.call_forms) == 3  # tried, kept, tried again
    assert [r.getMessage() for r in caplog.records].count(
        f"MCP Gate at {GATE} does not take tool call reports (older than 1.7)") == 1


async def test_shutdown_sends_waiting_reports_before_closing_the_client(env, monkeypatch):
    await _approve_all(env)
    await _call(env, "Folio_docs")
    order = []
    real_post = env.client._post

    async def post(path, form):
        order.append(path)
        return await real_post(path, form)

    async def close():
        order.append("close")

    monkeypatch.setattr(env.client, "_post", post)
    monkeypatch.setattr(env.client, "close", close)
    async with TP.tool_policy_lifespan():
        pass
    assert order == ["/oauth/calls", "close"]
    assert [c["tool"] for c in env.gate.calls] == ["Folio.folder"]


def test_reported_names_follow_the_configured_prefix(env, monkeypatch):
    from src.fastmcp_tools import dynamic_tool_manager as DTM

    # tool_prefix changed while folders registered under the old one remain: still no folder name
    monkeypatch.setattr(DTM, "configured_tool_prefix", lambda: "Other")
    assert TP._reported_name("Folio_docs") == "Other.folder"
    assert TP._reported_name("Other_gone") == "Other.folder"
    # a prefix that folio_find also starts with: folio_find keeps its name
    monkeypatch.setattr(DTM, "configured_tool_prefix", lambda: "folio")
    assert TP._reported_name(env.find) == env.find
    assert TP._reported_name("folio_reports") == "folio.folder"
