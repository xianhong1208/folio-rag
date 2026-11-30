"""Folder tools are shared by name; each person's folder description is theirs alone.

Two people may each own a folder called ``docs``. Both are served by one registered tool
(``Folio_docs``), so that tool must hold nothing of either person: each caller's tools/list
shows only their own folder description, added when the list is built.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from starlette.testclient import TestClient

from src.fastmcp_tools import auth_filtered_mcp as afm
from src.fastmcp_tools import mcp_gate_hooks as hooks
from src.fastmcp_tools.dynamic_tool_manager import (DynamicToolManager, build_folder_tool,
                                                    folder_tool_template)

ANN = "0b6f2c1e-1111-4a2b-9c3d-00000000a11e"
BEN = "0b6f2c1e-2222-4a2b-9c3d-00000000b0b0"
CAL = "0b6f2c1e-3333-4a2b-9c3d-00000000ca11"
ANN_DESC = "Ann's contracts with Northwind, renewal dates"
BEN_DESC = "Ben's hiking trip receipts"


async def _query(**kwargs):
    return [{"folder": kwargs["folder_name"]}]


def _cfg():
    return SimpleNamespace(app=SimpleNamespace(tool_prefix="Folio"))


@pytest.fixture()
def server(gate_verifier):
    """A real AuthFilteredFastMCP with the real DynamicToolManager; only the DB is faked."""
    from src.auth.dependencies import set_token_verifier

    folders = {f"sub:{ANN}": [SimpleNamespace(name="docs")],
               f"sub:{BEN}": [SimpleNamespace(name="docs")],
               f"sub:{CAL}": [SimpleNamespace(name="docs")]}
    get = lambda user_token=None, **kw: folders.get(user_token, [])  # noqa: E731
    mcp = afm.AuthFilteredFastMCP("t")
    DynamicToolManager._instance = None
    m = DynamicToolManager.initialize(mcp)
    m._registered_tools, m._token_folder_to_tool = {}, {}
    m._token_folder_descriptions, m._tool_to_folder = {}, {}
    set_token_verifier(gate_verifier)
    afm._filter_cache.clear()
    with patch("src.fastmcp_tools.dynamic_tool_manager.Config.get_config_model", return_value=_cfg()), \
            patch("src.fastmcp_tools.dynamic_tool_manager.FolderDB.get", side_effect=get), \
            patch.object(afm.FolderDB, "get", side_effect=get), \
            patch("src.fastmcp_tools.find_tool.find_description_for", return_value=None), \
            patch("src.adapter.folder_claim.claim_for", new=AsyncMock(return_value=[])):
        yield SimpleNamespace(mcp=mcp, manager=m, folders=folders)
    set_token_verifier(None)
    afm._filter_cache.clear()
    DynamicToolManager._instance = None


def _list_over_http(mcp, token):
    """tools/list through the MCP HTTP transport, as a client sends it."""
    app = mcp.http_app(transport="http", stateless_http=True, json_response=True)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
               "MCP-Protocol-Version": "2025-06-18"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    afm._filter_cache.clear()
    with TestClient(app) as http:
        r = http.post("/mcp", json=body, headers=headers)
    assert r.status_code == 200, r.text
    return {t["name"]: t["description"] for t in r.json()["result"]["tools"]}


def _register(server, owner, desc):
    assert server.manager.register_folder_tool("docs", _query, folder_description=desc,
                                               user_token=f"sub:{owner}")


@pytest.mark.parametrize("first", ["ann", "ben"])
def test_same_named_folders_list_only_the_callers_own_description(server, tokens, first):
    order = [(ANN, ANN_DESC), (BEN, BEN_DESC)]
    for owner, desc in (order if first == "ann" else order[::-1]):
        _register(server, owner, desc)
    ann = _list_over_http(server.mcp, tokens.make(sub=ANN))["Folio_docs"]
    ben = _list_over_http(server.mcp, tokens.make(sub=BEN))["Folio_docs"]
    assert ANN_DESC in ann and BEN_DESC not in ann
    assert BEN_DESC in ben and ANN_DESC not in ben


def test_a_same_named_folder_without_a_description_shows_no_one_elses(server, tokens):
    _register(server, ANN, ANN_DESC)
    _register(server, CAL, None)
    cal = _list_over_http(server.mcp, tokens.make(sub=CAL))["Folio_docs"]
    assert ANN_DESC not in cal
    assert cal == build_folder_tool("docs", "Folio_docs", _query).description


async def test_the_registered_folder_tool_holds_no_persons_description(server):
    _register(server, ANN, ANN_DESC)
    _register(server, BEN, BEN_DESC)
    registered = await server.mcp.get_tool("Folio_docs")
    assert ANN_DESC not in registered.description and BEN_DESC not in registered.description
    plain = build_folder_tool("docs", "Folio_docs", _query)
    assert hooks.tool_hash(hooks.mcp_tool_dict(registered)) == hooks.tool_hash(hooks.mcp_tool_dict(plain))


def test_folder_template_is_the_registered_tool_with_the_folder_left_out(server):
    # What MCP Gate pins (Folio.folder) is what every folder tool is built from: registering
    # folders with descriptions does not change it.
    with patch("src.fastmcp_tools.dynamic_tool_manager.Config.get_config_model", return_value=_cfg()):
        before = hooks.tool_hash(hooks.mcp_tool_dict(folder_tool_template()))
        _register(server, ANN, ANN_DESC)
        after = hooks.tool_hash(hooks.mcp_tool_dict(folder_tool_template()))
    assert before == after
    assert ANN_DESC not in folder_tool_template("Folio").description


def test_a_changed_description_shows_in_the_next_list(server, tokens):
    _register(server, ANN, "first text")
    token = tokens.make(sub=ANN)
    app_list = lambda: _list_over_http_cached(server.mcp, token)  # noqa: E731
    assert "first text" in app_list()["Folio_docs"]
    _register(server, ANN, "second text")
    listed = app_list()["Folio_docs"]
    assert "second text" in listed and "first text" not in listed
    _register(server, ANN, None)
    assert "second text" not in app_list()["Folio_docs"]


def _list_over_http_cached(mcp, token):
    """Like _list_over_http, but keeps the 60 s per-token list cache as a running server does."""
    app = mcp.http_app(transport="http", stateless_http=True, json_response=True)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
               "MCP-Protocol-Version": "2025-06-18", "Authorization": f"Bearer {token}"}
    with TestClient(app) as http:
        r = http.post("/mcp", json=body, headers=headers)
    return {t["name"]: t["description"] for t in r.json()["result"]["tools"]}


def test_a_person_with_no_same_named_folder_sees_the_same_list(server, tokens):
    """Someone without a ``docs`` folder is unaffected by other people's ``docs`` folders."""
    other = "0b6f2c1e-4444-4a2b-9c3d-0000000d0d0e"
    server.folders[f"sub:{other}"] = [SimpleNamespace(name="notes")]
    assert server.manager.register_folder_tool("notes", _query, folder_description="Dee's notes",
                                               user_token=f"sub:{other}")
    alone = _list_over_http(server.mcp, tokens.make(sub=other))
    _register(server, ANN, ANN_DESC)
    _register(server, BEN, BEN_DESC)
    assert _list_over_http(server.mcp, tokens.make(sub=other)) == alone
    assert set(alone) == {"Folio_notes"}


def test_unregistering_one_person_keeps_the_others_description(server, tokens):
    _register(server, ANN, ANN_DESC)
    _register(server, BEN, BEN_DESC)
    server.manager.unregister_folder_tool("docs", f"sub:{ANN}")
    ben = _list_over_http(server.mcp, tokens.make(sub=BEN))["Folio_docs"]
    assert BEN_DESC in ben and ANN_DESC not in ben
    assert "Folio_docs" not in _list_over_http(server.mcp, tokens.make(sub=ANN))


def test_a_sole_owner_sees_the_layout_folio_always_listed(server, tokens):
    """Purpose under the title, notes at the end: what an owner whose folder name nobody else
    uses has always seen."""
    _register(server, ANN, ANN_DESC)
    listed = _list_over_http(server.mcp, tokens.make(sub=ANN))["Folio_docs"]
    title = "**Search tool for the 'docs' folder**"
    plain = build_folder_tool("docs", "Folio_docs", _query).description
    assert plain.startswith(title + "\n\n## Three modes")
    expected = (title + f"\n\nFolder purpose: {ANN_DESC}\n\n" + plain[len(title) + 2:]
                + f"\n\nFolder notes: {ANN_DESC}")
    assert listed == expected
