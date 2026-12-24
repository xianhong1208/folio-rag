"""MCP Gate's tool approvals and tool access rules on Folio's ``/mcp`` (``auth.tool_policy``).

Off by default. When on, Folio runs MCP Gate's own middleware (``mcp_gate_hooks.py``, vendored
unchanged): a tool is listed and callable only when an admin approved its definition in the MCP
Gate console, the server's access rules (deny / "only these tools" per token, client, user or
group) apply to each token, and a call that only lacks a scope gets an HTTP 403
``insufficient_scope`` step-up challenge. The policy is polled from ``POST <MCP Gate>/oauth/policy``
with the resource-server client of the revocation feed (``auth.revocation.client_id`` /
``client_secret``) and cached in ``storage/.mcp_gate_policy.json`` (mode 600).

Folder tools. Folio lists one ``Folio_<folder>`` tool per folder of the caller, and adds the
caller's own folder notes to its description (``folio_find`` gets the caller's tags and metadata
keys). Pinned as listed, every folder anyone creates would wait for an admin, the hash would
differ per person, and folder names and notes would be sent to MCP Gate. So Folio pins what its
code defines instead: every folder tool is pinned, reported and ruled as one tool,
``Folio.folder`` (the folder tool with the folder left out, ``folder_tool_template``), and every
other tool by its registered definition, before any per-caller text is added. One approval then
covers every folder; a Folio upgrade that changes the folder tool's parameters or text hides all
folder tools until the new definition is approved. Rules and scopes name ``Folio.folder`` for
folder tools (which folders a person has is still Folio's own ownership check). MCP Gate's own
requests (refresh, scan, "Inspect as") are shown exactly that list: the registered tools and
``Folio.folder``.

Tool call reports and quotas (MCP Gate 1.7). ``MCPGateToolAudit`` runs first and reports each call
(tool, token id, outcome, duration; never arguments or results) to ``POST <MCP Gate>/oauth/calls``
in the background; an MCP Gate older than 1.7 has no such endpoint, which is logged once while calls
go on. The same rule as pinning applies: a folder tool is reported as ``Folio.folder``, so no folder
name reaches MCP Gate, and a quota set on ``Folio.folder`` counts the calls of every folder tool.
Unsent calls are kept in memory only (no spool file) and sent on shutdown.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import httpx

from src.fastmcp_tools import mcp_gate_hooks as hooks
from src.log import get_auth_logger

logger = get_auth_logger()

CACHE_FILE_NAME = ".mcp_gate_policy.json"
REQUEST_TIMEOUT_SEC = 10.0


@dataclass(frozen=True)
class ToolPolicySettings:
    """Resolved ``auth.tool_policy`` settings."""

    mcp_gate_url: str  # where this server reaches MCP Gate (auth.internal_url or the issuer)
    audience: str
    client_id: str
    client_secret: str = field(repr=False)
    poll_interval: float = 15.0
    fail_open: bool = False
    cache_file: Optional[str] = None


def build_tool_policy_settings(config, *, mcp_gate_url: Optional[str], audience: Optional[str],
                               storage_root: Optional[str],
                               env_refs: Optional[Mapping[str, str]] = None) -> Optional[ToolPolicySettings]:
    """``auth.tool_policy`` resolved, or None when it is off.

    Raises RuntimeError when it is on but cannot work (no resource-server client, a literal secret),
    so the server refuses to start rather than run without the approvals it was told to enforce.
    """
    auth = getattr(config, "auth", None)
    policy = getattr(auth, "tool_policy", None)
    if policy is None or not getattr(policy, "enabled", False):
        return None
    if not getattr(auth, "enabled", False) or not mcp_gate_url or not audience:
        logger.warning("auth.tool_policy.enabled is ignored: authentication is disabled")
        return None
    rev = getattr(auth, "revocation", None)
    client_id = (getattr(rev, "client_id", None) or "").strip()
    client_secret = (getattr(rev, "client_secret", None) or "").strip()
    if not client_id or not client_secret:
        raise RuntimeError(
            "auth.tool_policy.enabled is true but auth.revocation.client_id / client_secret are empty: the "
            "tool policy is read with the resource-server client of the revocation feed (register a "
            "confidential client in MCP Gate, bind it to this server and set FOLIO_REVOCATION_CLIENT_ID / "
            "FOLIO_REVOCATION_CLIENT_SECRET)")
    if env_refs is not None and "auth.revocation.client_secret" not in env_refs:
        raise RuntimeError(
            "auth.revocation.client_secret must be an ${ENV_VAR} reference, not a literal value "
            "(e.g. client_secret: \"${FOLIO_REVOCATION_CLIENT_SECRET}\")")
    return ToolPolicySettings(
        mcp_gate_url=str(mcp_gate_url).rstrip("/"),
        audience=str(audience),
        client_id=client_id,
        client_secret=client_secret,
        poll_interval=float(getattr(policy, "poll_interval_sec", 15) or 15),
        fail_open=str(getattr(policy, "fail_mode", "closed")) == "open",
        cache_file=str(Path(storage_root) / CACHE_FILE_NAME) if storage_root else None,
    )


class FeedClient:
    """What MCPGateToolPinning needs from its verifier: the MCP Gate URL, the audience and an
    authenticated form POST (Folio verifies tokens with its own verifier, src/auth/)."""

    def __init__(self, settings: ToolPolicySettings, *, http_client: Optional[httpx.AsyncClient] = None):
        self.center = settings.mcp_gate_url
        self.audience = settings.audience
        self._settings = settings
        self._own_client = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC)

    async def _post(self, path: str, form: dict) -> dict:
        data = {"client_id": self._settings.client_id, "client_secret": self._settings.client_secret, **form}
        resp = await self._http.post(f"{self.center}{path}", data=data)
        resp.raise_for_status()
        return resp.json()

    async def close(self) -> None:
        if self._own_client:
            await self._http.aclose()


def _is_folder_tool(name: str) -> bool:
    """A per-folder tool (registered by DynamicToolManager), as opposed to folio_find and other
    tools whose definition is the same for everyone."""
    from src.fastmcp_tools.dynamic_tool_manager import DynamicToolManager

    try:
        return name in DynamicToolManager.get_instance().get_registered_tools()
    except RuntimeError:  # the rag module is off: no folder tools
        return False


def _reported_name(name: str) -> str:
    """The name a call is reported under: ``Folio.folder`` for a folder tool, and for any other
    ``<prefix>_`` name (a folder deleted during the call, a folder name guessed by the caller), so
    no folder name reaches MCP Gate; Folio's other tools (``folio_find``) under their own name."""
    from src.fastmcp_tools.dynamic_tool_manager import configured_tool_prefix, folder_template_name
    from src.fastmcp_tools.find_tool import FIND_TOOL_NAME

    if _is_folder_tool(name) or (name != FIND_TOOL_NAME and name.startswith(configured_tool_prefix() + "_")):
        return folder_template_name()
    return name


def _folder_tools_possible() -> bool:
    from src.fastmcp_tools.dynamic_tool_manager import DynamicToolManager

    try:
        DynamicToolManager.get_instance()
    except RuntimeError:
        return False
    return True


class FolioToolAudit(hooks.MCPGateToolAudit):
    """MCPGateToolAudit reporting every folder tool as ``Folio.folder`` (``_reported_name``). Both
    paths that record a call, the middleware and the step-up gate's challenge, go through record()."""

    def record(self, claims, tool: str, *args: Any, **kwargs: Any) -> None:
        super().record(claims, _reported_name(tool), *args, **kwargs)


class FolioToolQuotas(hooks.ToolQuotas):
    """ToolQuotas matching a folder tool's call against quotas set on ``Folio.folder``."""

    def __init__(self, policy_name):
        super().__init__()
        self._policy_name = policy_name

    def take(self, quotas: list, claims: Mapping[str, Any], tool: str) -> Optional[str]:
        return super().take(quotas, claims, self._policy_name(tool))


class FolioToolPinning(hooks.MCPGateToolPinning):
    """MCPGateToolPinning with every folder tool pinned and ruled as ``Folio.folder``, and every
    other tool pinned by its registered definition (see the module docstring)."""

    def __init__(self, client: FeedClient, *, server: Any, **kwargs: Any):
        super().__init__(client, **kwargs)
        self.server = server
        self._template: Any = None
        self.quotas = FolioToolQuotas(self._policy_name)

    # -- what is pinned --------------------------------------------------------------------
    def folder_template(self):
        if self._template is None:
            from src.fastmcp_tools.dynamic_tool_manager import folder_tool_template
            self._template = folder_tool_template()
        return self._template

    def _pinned_tool(self, tool: Any) -> Any:
        return self.folder_template() if _is_folder_tool(tool.name) else tool

    def _policy_name(self, name: str) -> str:
        return self.folder_template().name if _is_folder_tool(name) else name

    def _note(self, tool: Any) -> Optional[str]:
        return super()._note(self._pinned_tool(tool))

    def access(self, tool: str, claims: Optional[Mapping[str, Any]]) -> dict:
        return super().access(self._policy_name(tool), claims)

    async def _registered(self, tool: Any) -> Any:
        """The tool as registered: the listed one may carry the caller's folder notes or vocabulary."""
        if _is_folder_tool(tool.name):
            return tool
        try:
            registered = await self.server.get_tool(tool.name)
        except Exception:  # noqa: BLE001 - fall back to the listed definition
            registered = None
        return registered if registered is not None else tool

    # -- tools/list ------------------------------------------------------------------------
    async def on_list_tools(self, context, call_next):
        tools = await call_next(context)
        await self._ensure_started()
        claims = self._token_claims()
        if self._is_mcp_gate_probe(claims):
            # MCP Gate records what Folio pins: the registered tools and the folder template.
            listed = [await self._registered(t) for t in tools if not _is_folder_tool(t.name)]
            if _folder_tools_possible():
                listed.append(self.folder_template())
            for tool in listed:
                self._note(tool)
            return listed
        self._log_closed()
        visible = []
        for tool in tools:
            digest = self._note(await self._registered(tool))
            if digest is not None and self.is_allowed(digest) and \
                    self.access(tool.name, claims)["decision"] != hooks.ACCESS_HIDDEN:
                visible.append(tool)  # as listed: the caller's own description stays
        return visible

    def status(self) -> dict:
        policy = self._policy
        access = self.access_policy
        state = self.state
        return {
            "status": "degraded" if state == "closed" else "healthy",
            "enabled": True,
            "state": state,  # feed | cache | open | closed
            "approved_definitions": len(policy["approved"]) if policy else 0,
            "access_rules": len(access["rules"]) if access else None,
            "fail_mode": "open" if self.fail_open else "closed",
            "poll_interval_sec": self.poll_interval,
        }


# -- module state ---------------------------------------------------------------------------

_pinning: Optional[FolioToolPinning] = None
_audit: Optional[FolioToolAudit] = None


def get_tool_pinning() -> Optional[FolioToolPinning]:
    return _pinning


def get_tool_audit() -> Optional[FolioToolAudit]:
    return _audit


def install_tool_policy(mcp, settings: Optional[ToolPolicySettings]) -> Optional[list]:
    """Add the audit (first) and pinning middleware to ``mcp`` and return the ASGI middleware for
    ``http_app`` (the step-up gate), or None when the tool policy is off (nothing is added)."""
    global _pinning, _audit
    _pinning = None
    _audit = None
    if settings is None:
        logger.info("MCP Gate tool approvals and access rules: DISABLED (auth.tool_policy.enabled: false) - "
                    "every tool is listed to every token")
        return None
    from starlette.middleware import Middleware

    client = FeedClient(settings)
    audit = FolioToolAudit(client)
    pinning = FolioToolPinning(
        client,
        server=mcp,
        cache_file=settings.cache_file,
        fail_open=settings.fail_open,
        poll_interval=settings.poll_interval,
    )
    mcp.middleware.insert(0, audit)  # first: it also sees the calls pinning refuses
    mcp.add_middleware(pinning)
    _pinning = pinning
    _audit = audit
    logger.info(
        f"MCP Gate tool approvals and access rules: ENABLED (policy: {settings.mcp_gate_url}/oauth/policy, "
        f"client: {settings.client_id}, poll every {settings.poll_interval:g}s, "
        f"fail_mode: {'open' if settings.fail_open else 'closed'}, cache: {settings.cache_file}); "
        f"tool calls reported to {settings.mcp_gate_url}/oauth/calls")
    return [Middleware(hooks.MCPGateScopeGate, pinning=pinning, server=mcp, audit=audit)]


def tool_policy_status() -> Optional[dict]:
    """Health view, or None when the tool policy is off."""
    return _pinning.status() if _pinning is not None else None


@asynccontextmanager
async def tool_policy_lifespan():
    """Send the waiting call reports, stop the policy poller and close their HTTP client on
    shutdown (no-op when off)."""
    try:
        yield
    finally:
        audit, pinning = _audit, _pinning
        if audit is not None:
            await audit.close()  # before the client it sends with is closed
        if pinning is not None:
            await pinning.close()
            await pinning.verifier.close()


def tool_policy_settings_from_config(config) -> Optional[ToolPolicySettings]:
    """build_tool_policy_settings with this server's MCP Gate address, audience and storage root."""
    from src.auth.mcp_gate_auth import settings_from_config
    from src.config.config_manager import Config
    from src.storage.file_storage import FileStorage

    auth = settings_from_config(config)
    return build_tool_policy_settings(
        config,
        mcp_gate_url=auth.fetch_base if auth else None,
        audience=auth.audience if auth else None,
        storage_root=str(FileStorage.STORAGE_ROOT),
        env_refs=Config.get_env_refs(),
    )
