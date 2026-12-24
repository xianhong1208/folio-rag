# Vendored from MCP Gate (github.com/xianhong1208/MCP_Gate) examples/mcp_gate_hooks.py at tag v1.7.2 (bba3657),
# unchanged below this header. Update it by copying the file again; tests/test_mcp_gate_tool_policy.py
# checks it against MCP Gate's golden vectors (tests/fixtures/mcp_gate/). Folio uses MCPGateToolPinning,
# MCPGateScopeGate and MCPGateToolAudit through src/fastmcp_tools/tool_policy.py; MCPGateVerifier is unused
# (Folio has its own).
# ruff: noqa
"""MCPGateVerifier: FastMCP's JWTVerifier plus MCP Gate's revocation feed and usage reports.

A plain ``JWTVerifier`` checks tokens offline against the JWKS, which is fast but has two gaps: a token the
owner revoked keeps working until it expires, and MCP Gate never learns that the token was used. This
verifier closes both without introspecting every request:

* every ``poll_interval`` seconds it fetches ``POST <issuer>/oauth/revoked`` (revoked, not yet expired
  tokens) and rejects those jtis locally;
* every ``flush_interval`` seconds it reports how often each jti was verified to
  ``POST <issuer>/oauth/usage``, which feeds the token's "last used" and the dashboard statistics.

Both endpoints require a *confidential* client registered in the MCP Gate console (OAuth Clients ->
Register trusted client) and bound to this server as its resource server (``resource_service_id`` when
registering it, or ``PUT /api/oauth/clients/{client_id}/resource-server``); the feed and usage reports then
cover only tokens whose audience is this server. Give the verifier either that client's secret or, for ``private_key_jwt``
clients, the private key PEM and its kid.

Usage::

    from fastmcp.server.auth import RemoteAuthProvider
    from mcp_gate_hooks import MCPGateVerifier

    auth = RemoteAuthProvider(
        token_verifier=MCPGateVerifier(
            jwks_uri="https://auth.example.com/.well-known/jwks.json",
            issuer="https://auth.example.com",
            audience="https://mcp.example.com/mcp",
            client_id="mcpc_...", client_secret="...",
        ),
        authorization_servers=["https://auth.example.com"],
        base_url="https://mcp.example.com",
    )

MCPGateToolPinning is a FastMCP middleware that enforces MCP Gate's tool approvals on this server (#33): every tool
definition is pinned by a hash, and only definitions an admin approved in the console are listed by ``tools/list``
or run by ``tools/call``. A new or changed tool is hidden at once and reported to MCP Gate, where it waits in the
console as pending. It reads ``POST <issuer>/oauth/policy`` with the verifier's client::

    verifier = MCPGateVerifier(...)                       # as above
    mcp = FastMCP(name="demo", auth=RemoteAuthProvider(token_verifier=verifier, ...),
                  middleware=[MCPGateToolPinning(verifier, cache_file="mcp_gate_policy.json")])

The same middleware enforces the server's tool access rules (#37): it polls with ``features=rules1`` and MCP Gate
answers with the policy as well (feed format 2): which scopes unlock each tool, and per-token / per-client /
per-user "deny" and "only these tools" rules (groups already expanded to their members). On ``tools/list`` a tool
the token may never call is hidden and one that more scope would unlock is listed; on ``tools/call`` the first is
refused like an unknown tool and the second with an error naming the scope to ask for.

MCPGateScopeGate is the ASGI half of the same check (step-up): a ``tools/call`` that only lacks a scope gets a real
HTTP 403 ``insufficient_scope`` challenge before FastMCP answers, so MCP clients that support step-up ask the user for
that scope and retry. Clients that do not still see the reason, which names the scope to add.

It also enforces the server's quotas (#43, ``features=quotas1``): calls per minute and per day for a token, client, user
or every caller. This server counts and refuses; MCP Gate supplies what the server's other processes used today.

MCPGateToolAudit (#41) reports every tool call to MCP Gate (tool, caller, outcome, duration; never arguments or
results), in the background. Put it first in the middleware list and pass it to MCPGateScopeGate as ``audit``.

Copy this single file next to your server; it needs only ``fastmcp`` and ``httpx`` (``pyjwt`` and
``cryptography`` as well when using ``private_key_pem``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import uuid
from collections import Counter, deque
from contextvars import ContextVar
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

import httpx
from fastmcp.exceptions import NotFoundError, ToolError, ValidationError
from fastmcp.server.auth.providers.jwt import JWTVerifier
from fastmcp.server.middleware import Middleware

ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
logger = logging.getLogger("mcp_gate_hooks")


class MCPGateVerifier(JWTVerifier):
    def __init__(
        self,
        *,
        client_id: str,
        client_secret: Optional[str] = None,
        private_key_pem: Optional[str] = None,
        kid: Optional[str] = None,
        assertion_alg: str = "RS256",
        poll_interval: float = 15.0,
        flush_interval: float = 30.0,
        http_client: Optional[httpx.AsyncClient] = None,
        **jwt_verifier_kwargs: Any,
    ):
        if not client_secret and not private_key_pem:
            raise ValueError("MCPGateVerifier needs client_secret or private_key_pem")
        if not jwt_verifier_kwargs.get("issuer") or isinstance(jwt_verifier_kwargs["issuer"], list):
            raise ValueError("MCPGateVerifier needs a single issuer (the MCP Gate URL)")
        super().__init__(http_client=http_client, **jwt_verifier_kwargs)
        self.center = str(jwt_verifier_kwargs["issuer"]).rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.private_key_pem = private_key_pem
        self.kid = kid
        self.assertion_alg = assertion_alg
        self.poll_interval = poll_interval
        self.flush_interval = flush_interval
        self._http = http_client or httpx.AsyncClient(timeout=10.0)
        self._revoked: dict[str, int] = {}       # jti -> exp
        self._pending: dict[str, list] = {}      # jti -> [count, last_seen]
        self._last_poll: Optional[int] = None
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ verification
    async def verify_token(self, token: str):
        self._ensure_running()
        result = await super().verify_token(token)
        if result is None:
            return None
        if (result.claims or {}).get("token_use") != "access":
            # Only access tokens authorize requests. MCP Gate's refresh tokens name its token endpoint as their
            # audience, but refresh tokens from releases before 1.2 carried this server's audience.
            logger.info("Bearer token rejected for client %s: not an access token", result.client_id)
            return None
        jti = (result.claims or {}).get("jti")
        if jti and jti in self._revoked:
            logger.info("Bearer token rejected for client %s: revoked (jti %s)", result.client_id, jti)
            return None
        if jti:
            entry = self._pending.setdefault(jti, [0, 0])
            entry[0] += 1
            entry[1] = int(time.time())
        return result

    # ------------------------------------------------------------------ background sync
    def _ensure_running(self) -> None:
        if self._task is None or self._task.done():
            try:
                self._task = asyncio.get_running_loop().create_task(self._run())
            except RuntimeError:
                pass  # no loop yet (verifier constructed at import time); the first request will start it

    async def _run(self) -> None:
        next_poll = 0.0
        next_flush = time.monotonic() + self.flush_interval
        while True:
            now = time.monotonic()
            # Schedule the next attempt before trying: a failure (MCP Gate unreachable) waits one interval
            # instead of retrying, and logging, every half second
            if now >= next_poll:
                next_poll = now + self.poll_interval
                try:
                    await self.poll_revoked()
                except Exception as e:  # keep the loop alive; the next interval retries
                    logger.warning("MCP Gate revocation feed poll failed: %s", e)
            if now >= next_flush:
                next_flush = now + self.flush_interval
                try:
                    await self.flush_usage()
                except Exception as e:
                    logger.warning("MCP Gate usage report failed: %s", e)
            await asyncio.sleep(max(0.5, min(next_poll, next_flush) - time.monotonic()))

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
        try:
            await self.flush_usage()
        finally:
            await self._http.aclose()

    async def sync_once(self) -> None:
        """Poll the feed and flush usage right now (tests, shutdown hooks)."""
        await self.poll_revoked()
        await self.flush_usage()

    async def poll_revoked(self) -> None:
        form = {"since": str(self._last_poll)} if self._last_poll is not None else {}
        data = await self._post("/oauth/revoked", form)
        now = int(data.get("now", time.time()))
        for item in data.get("revoked", []):
            self._revoked[item["jti"]] = int(item.get("exp", now + 3600))
        # forget entries once the token would have expired anyway
        for jti in [j for j, exp in self._revoked.items() if exp < now]:
            self._revoked.pop(jti, None)
        # overlap the window by a few seconds so a revocation racing the previous poll is not missed
        self._last_poll = max(0, now - 5)

    async def flush_usage(self) -> None:
        async with self._lock:
            batch, self._pending = self._pending, {}
        if not batch:
            return
        events = [{"jti": jti, "count": count, "last_seen": last_seen} for jti, (count, last_seen) in batch.items()]
        try:
            await self._post("/oauth/usage", {"events": json.dumps(events)})
        except Exception:
            async with self._lock:  # put the batch back so nothing is lost on a transient failure
                for jti, (count, last_seen) in batch.items():
                    entry = self._pending.setdefault(jti, [0, 0])
                    entry[0] += count
                    entry[1] = max(entry[1], last_seen)
            raise

    # ------------------------------------------------------------------ client authentication
    def _auth_fields(self) -> dict:
        if self.private_key_pem:
            import jwt  # pyjwt, only needed for private_key_jwt clients

            now = int(time.time())
            assertion = jwt.encode(
                {"iss": self.client_id, "sub": self.client_id, "aud": f"{self.center}/oauth/token",
                 "iat": now, "exp": now + 60, "jti": uuid.uuid4().hex},
                self.private_key_pem, algorithm=self.assertion_alg, headers={"kid": self.kid} if self.kid else None,
            )
            return {"client_assertion_type": ASSERTION_TYPE, "client_assertion": assertion}
        return {"client_id": self.client_id, "client_secret": self.client_secret}

    async def _post(self, path: str, form: dict) -> dict:
        r = await self._http.post(f"{self.center}{path}", data={**self._auth_fields(), **form})
        r.raise_for_status()
        return r.json()


# ====================================================================== tool pinning (#33)
# A copy of MCP Gate's pin definition (src/tool_pinning/hashing.py, version 1), so this file needs nothing from MCP
# Gate's package. It must produce the same digest byte for byte; MCP Gate's tests check it against the golden vectors.
#
# The pin of a tool is the SHA-256 (lowercase hex) of the UTF-8 encoding of a canonical JSON text: of the tool as
# tools/list returns it, keep only the six fields below, leave out any that is absent or null, sort keys at every
# depth, no whitespace, non-ASCII written as itself, NaN / Infinity refused, array order kept.
HASH_VERSION = 1
HASHED_FIELDS = ("name", "title", "description", "inputSchema", "outputSchema", "annotations")


def canonical_tool(tool: Mapping[str, Any]) -> dict:
    return {key: tool[key] for key in HASHED_FIELDS if tool.get(key) is not None}


def canonical_json(tool: Mapping[str, Any]) -> str:
    return json.dumps(canonical_tool(tool), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def tool_hash(tool: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(tool).encode("utf-8")).hexdigest()


def mcp_tool_dict(tool: Any) -> dict:
    """A FastMCP tool as tools/list sends it (MCP field names, unset fields left out): the form that is hashed."""
    return tool.to_mcp_tool(name=tool.name).model_dump(mode="json", by_alias=True, exclude_none=True)


# ====================================================================== tool access rules (#37)
# A copy of MCP Gate's evaluator (src/tool_policy/evaluate.py, rules version 1), so this file needs nothing from MCP
# Gate's package. It must give the same verdict for every input; MCP Gate's tests check it against the golden vectors
# (tests/fixtures/tool_policy_vectors.json) and against MCP Gate's own function on generated policies.
#
# Precedence, first match decides: not approved -> hidden; a "deny" rule matching the token names the tool -> hidden;
# "only" rules match the token and one of them leaves the tool out -> hidden; the tool has scopes and the token holds
# none -> needs_scope (listed, call refused naming the challenge scope); the tool has no scope and the server
# requires one -> hidden; otherwise allowed. A rule with an unknown effect denies the tools it names (every tool when
# it names none); a rule with an unknown subject kind matches every token (both fail closed).
RULES_VERSION = 1
FEATURES = "rules1 quotas1"  # sent with every poll: MCP Gate answers with the access policy (format 2) and quotas

ACCESS_ALLOWED = "allowed"
ACCESS_HIDDEN = "hidden"
ACCESS_NEEDS_SCOPE = "needs_scope"

_ALL_TOOLS = "*"
_KNOWN_EFFECTS = ("deny", "only")
_CLAIM_OF_KIND = {"pat": "jti", "client": "client_id", "user": "sub"}


def _token_scopes(token: Mapping[str, Any]) -> set:
    raw = token.get("scope")
    if isinstance(raw, str):
        return set(raw.split())
    if isinstance(raw, (list, tuple)):
        return {s for s in raw if isinstance(s, str)}
    return set()


def subject_matches(subject: Any, token: Mapping[str, Any]) -> bool:
    if not isinstance(subject, dict):
        return True
    claim = _CLAIM_OF_KIND.get(subject.get("kind"))
    if claim is None:
        return True
    value = token.get(claim)
    return isinstance(value, str) and value != "" and value == subject.get("id")


def _rule_names(rule: dict) -> list:
    tools = rule.get("tools")
    return [t for t in tools if isinstance(t, str)] if isinstance(tools, list) else []


def _rule_names_tool(rule: dict, tool: str) -> bool:
    names = _rule_names(rule)
    return _ALL_TOOLS in names or tool in names


def _rule_active(rule: dict, now: Optional[float]) -> bool:
    expires = rule.get("expires_at")
    if expires is None or now is None:
        return True
    try:
        return float(expires) > float(now)
    except (TypeError, ValueError):
        return True


def _access_verdict(decision: str, reason: str, *, rule_ids=(), scopes=(), challenge: Optional[str] = None) -> dict:
    return {"decision": decision, "reason": reason, "rule_ids": sorted({str(r) for r in rule_ids}),
            "scopes": sorted(set(scopes)), "challenge": challenge}


def evaluate_access(policy: Mapping[str, Any], token: Mapping[str, Any], tool: str, *, approved: bool = True,
                    now: Optional[float] = None) -> dict:
    """The verdict for one tool and one token: ``{"decision", "reason", "rule_ids", "scopes", "challenge"}``."""
    if not approved:
        return _access_verdict(ACCESS_HIDDEN, "not_approved")
    rules = [r for r in (policy.get("rules") or []) if isinstance(r, dict) and _rule_active(r, now)
             and subject_matches(r.get("subject"), token)]
    denying = []
    for rule in rules:
        effect = rule.get("effect")
        if effect == "deny" and _rule_names_tool(rule, tool):
            denying.append(rule.get("id"))
        elif effect not in _KNOWN_EFFECTS and (not _rule_names(rule) or _rule_names_tool(rule, tool)):
            denying.append(rule.get("id"))
    if denying:
        return _access_verdict(ACCESS_HIDDEN, "denied_by_rule", rule_ids=denying)
    outside = [r.get("id") for r in rules if r.get("effect") == "only" and not _rule_names_tool(r, tool)]
    if outside:
        return _access_verdict(ACCESS_HIDDEN, "outside_only_rule", rule_ids=outside)
    entry = (policy.get("tool_scopes") or {}).get(tool) or {}
    any_of = sorted({s for s in (entry.get("any_of") or []) if isinstance(s, str) and s})
    if any_of:
        if _token_scopes(token) & set(any_of):
            return _access_verdict(ACCESS_ALLOWED, "ok", scopes=any_of)
        challenge = entry.get("challenge")
        if challenge not in any_of:
            challenge = any_of[0]
        return _access_verdict(ACCESS_NEEDS_SCOPE, "missing_scope", scopes=any_of, challenge=challenge)
    if policy.get("unscoped_tools") == "require":
        return _access_verdict(ACCESS_HIDDEN, "unscoped_tool_requires_scope")
    return _access_verdict(ACCESS_ALLOWED, "ok")


_HEX64 = re.compile(r"^[0-9a-f]{64}$")
CACHE_FORMAT = 2  # 2 (1.6) adds the access policy; a format 1 cache (1.5) is still read, as approvals only
NOT_AVAILABLE = "Tool {name!r} is not available on this server."
PROBE_CLAIM = "mcp_gate_probe"  # set by MCP Gate on the tokens of its own tools/list requests
PAT_CLIENT_ID = "mcp-gate-console"  # every personal access token carries this client_id


def scope_refusal(name: str, scope: str, claims: Optional[Mapping[str, Any]]) -> str:
    """Why a call needs more scope, and what this kind of token can do about it. Used both as the tool error and as
    the ``error_description`` of the step-up challenge, so a client that never re-authorizes still shows it."""
    claims = claims or {}
    head = f"Tool {name!r} requires the scope {scope!r}, which "
    if claims.get("client_id") == PAT_CLIENT_ID:
        return head + ("this personal access token does not carry. A personal access token cannot gain scopes: issue "
                       "a new one with that scope in MCP Gate (Tokens -> Issue token) and use it instead.")
    client = claims.get("client_id")
    if isinstance(client, str) and client and claims.get("sub") == client:  # client_credentials: no user behind it
        return head + (f"the token of client {client!r} does not carry. Request a token with scope={scope} from "
                       "MCP Gate; if MCP Gate refuses it, an admin must allow that scope for this client.")
    return head + ("this access token does not carry. Sign in again and approve that scope (many MCP clients offer "
                   "this on their own), or use a personal access token issued with it.")

try:  # which version of a versioned tool a call asks for (FastMCP's own helper; absent in other releases)
    from fastmcp.server.middleware.authorization import _requested_version
except ImportError:  # pragma: no cover - depends on the FastMCP release
    _requested_version = None

try:  # inlines $ref in tools/list unless the server says dereference_schemas=False
    from fastmcp.server.middleware.dereference import DereferenceRefsMiddleware
except ImportError:  # pragma: no cover - depends on the FastMCP release
    DereferenceRefsMiddleware = None


async def _as_listed(server: Any, tool: Any, context: Any = None) -> Any:
    """The tool with its schemas as the server's tools/list sends them, which is the form MCP Gate approves. FastMCP
    inlines $ref there, in a middleware that can run before or after this one and never runs for a call."""
    if DereferenceRefsMiddleware is None:
        return tool

    async def registered(_context):
        return [tool]

    for middleware in getattr(server, "middleware", ()):
        if isinstance(middleware, DereferenceRefsMiddleware):
            return (await middleware.on_list_tools(context, registered))[0]
    return tool


def _same_audience(a: Any, b: Any) -> bool:
    """Audiences compared the way MCP Gate stores them: scheme and host case-insensitive, no trailing slash."""
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    pa, pb = urlsplit(a.strip()), urlsplit(b.strip())
    return (pa.scheme.lower(), pa.netloc.lower(), pa.path.rstrip("/"), pa.query) == \
        (pb.scheme.lower(), pb.netloc.lower(), pb.path.rstrip("/"), pb.query)


class PolicyUnavailable(Exception):
    """The feed answered with something this middleware cannot use (wrong server, another hash version)."""


# ====================================================================== quotas (#43)
QUOTAS_VERSION = 1
_QUOTA_CLAIM = {"pat": "jti", "client": "client_id", "user": "sub", "everyone": "sub"}


class _CountedCall:
    """The call being answered, shared by MCPGateToolAudit (did its report arrive?) and ToolQuotas (which counts to
    take back once MCP Gate's usage includes it). ``state``: None (not reported yet), "reported" or "lost"."""
    __slots__ = ("counts", "state")

    def __init__(self):
        self.counts: list = []
        self.state: Optional[str] = None


_current_call: ContextVar[Optional[_CountedCall]] = ContextVar("mcp_gate_current_call", default=None)


def _is_quota(quota: Any) -> bool:
    if not isinstance(quota, dict) or not isinstance(quota.get("id"), str):
        return False
    subject, tools = quota.get("subject"), quota.get("tools")
    limits = [quota.get("per_minute"), quota.get("per_day")]
    return (isinstance(subject, dict) and subject.get("kind") in _QUOTA_CLAIM
            and (subject["kind"] == "everyone" or isinstance(subject.get("id"), str))
            and isinstance(tools, list) and all(isinstance(t, str) for t in tools)
            and any(n is not None for n in limits)
            and all(n is None or (type(n) is int and n >= 1) for n in limits))


def _wait_text(seconds: float) -> str:
    seconds = max(1, int(seconds + 0.999))
    if seconds < 120:
        return f"{seconds} s"
    minutes = -(-seconds // 60)
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h {minutes % 60} min"


class ToolQuotas:
    """Counts the calls of this process against the quotas MCP Gate sends.

    Per minute: the last 60 seconds of this process. Per day: what MCP Gate counted today from the reports of every
    process of this server, plus the calls let through here that MCP Gate may not have yet. A call is taken back from
    the second part once a usage answer that was asked for after its report arrived is in: never lost in between, at
    most counted twice until the next poll."""

    def __init__(self):
        self._recent: dict = {}         # (quota id, caller) -> times (monotonic) of the last minute
        self._used: dict = {}           # {quota id: {caller: calls today}} from MCP Gate
        self._own: Counter = Counter()  # (quota id, caller) -> calls today not known to be in _used
        self._open: list = []           # the _CountedCalls behind _own that can still be reported
        self._day = self._local_day()

    @staticmethod
    def _local_day() -> tuple:
        start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        return start.timestamp(), (start + timedelta(days=1)).timestamp()

    def _start_day(self, start: float, end: float) -> None:
        self._day = (start, end)
        self._used = {}
        self._own.clear()
        self._open.clear()

    def take(self, quotas: list, claims: Mapping[str, Any], tool: str) -> Optional[str]:
        """Count a call when every matching quota has room (None), else say why not and count nothing. There is no
        await in here, so calls arriving together cannot pass the limit together."""
        now, clock = time.time(), time.monotonic()
        if now >= self._day[1]:
            days = int((now - self._day[1]) // 86400)
            self._start_day(self._day[1] + days * 86400, self._day[1] + (days + 1) * 86400)
        minute, day = [], []
        for quota in quotas:
            subject = quota["subject"]
            caller = claims.get(_QUOTA_CLAIM[subject["kind"]])
            if not caller or (subject["kind"] != "everyone" and caller != subject["id"]):
                continue
            if _ALL_TOOLS not in quota["tools"] and tool not in quota["tools"]:
                continue
            key, per_minute, per_day = (quota["id"], caller), quota.get("per_minute"), quota.get("per_day")
            if per_day is not None:
                if self._used.get(key[0], {}).get(caller, 0) + self._own[key] >= per_day:
                    return self._refusal(tool, per_day, "day", self._day[1] - now)
                day.append(key)
            if per_minute is not None:
                times = self._recent.setdefault(key, deque())
                while times and times[0] <= clock - 60:
                    times.popleft()
                if len(times) >= per_minute:
                    return self._refusal(tool, per_minute, "minute", times[-per_minute] + 60 - clock)
                minute.append(times)
        for times in minute:
            times.append(clock)
        if day:
            self._own.update(day)
            call = _current_call.get()
            if call is not None:
                call.counts = day
                self._open.append(call)
        return None

    @staticmethod
    def _refusal(tool: str, limit: int, window: str, wait: float) -> str:
        return (f"Quota reached for tool '{tool}': {limit} call{'s' if limit != 1 else ''} per {window}. "
                f"Try again in {_wait_text(wait)}.")

    def reported(self) -> list:
        return [call for call in self._open if call.state == "reported"]

    def sync(self, usage: Any, reported: list) -> None:
        """Take over MCP Gate's usage; ``reported`` is what reported() returned before it was asked."""
        clock = time.monotonic()
        self._recent = {key: times for key, times in self._recent.items() if times and times[-1] > clock - 60}
        if not isinstance(usage, dict) or not isinstance(usage.get("used"), dict):
            return
        start, end = usage.get("day_start"), usage.get("day_end")
        if not all(isinstance(t, (int, float)) for t in (start, end)) or end <= time.time():
            return  # MCP Gate's clock is still on yesterday
        if start != self._day[0]:
            self._start_day(start, end)
        self._day = (start, end)
        self._used = {quota: dict(callers) for quota, callers in usage["used"].items() if isinstance(callers, dict)}
        done = set(map(id, reported))
        for call in self._open:
            if id(call) in done:
                self._own.subtract(call.counts)
        self._own = +self._own
        self._open = [call for call in self._open if id(call) not in done and call.state != "lost"]


class MCPGateToolPinning(Middleware):
    """Hide and refuse every tool whose definition MCP Gate has not approved.

    On ``tools/list`` it hashes the server's own tools and lists only the approved ones; on ``tools/call`` it hashes
    the tool being called and refuses it unless approved, with the same error as for a tool that does not exist
    (the reason goes to this server's log, not to the caller). Definitions MCP Gate does not know yet are reported
    to ``POST /oauth/tool-report`` right away, so they appear as pending in the console.

    The approved list comes from ``POST /oauth/policy``, polled every ``poll_interval`` seconds with the
    verifier's resource-server client. When MCP Gate cannot be reached, the last list received keeps being used;
    it is also written to ``cache_file`` (atomically, mode 600) so a restart without MCP Gate keeps it. A cache
    written for another issuer, audience or hash version, or older than ``max_cache_age`` seconds (when set), is
    ignored. Set ``cache_file=None`` to keep the list in memory only.

    Before any list was received (no answer from the feed yet, no usable cache) every tool is hidden: closed by
    default, with one log line saying why. ``fail_open=True`` lists and runs every tool until the first list
    arrives instead.

    Tool access rules (#37): each poll says ``features=rules1``, and MCP Gate answers with the server's access
    policy too (format 2). Every approved tool is then checked against the caller's token (``evaluate_access``):
    a tool the token may never call (a deny rule, outside an "only" rule, no scope where the server requires one)
    is hidden and refused like an unknown tool; a tool that more scope would unlock is listed, and its call is
    refused with an error naming the scope. The policy is kept and cached with the approvals, so the last rules
    received keep applying while MCP Gate is unreachable. An MCP Gate older than 1.6 answers format 1 (no rules):
    only approvals are enforced then. MCP Gate's own probe tokens still see every approved and unapproved tool.

    Quotas (#43): a call needs room in every quota that matches its token and tool, else it fails with an error that
    says when to try again (``ToolQuotas``). The quotas are cached like the rules; the counts are not, so a restart
    while MCP Gate is away starts them at zero. Run MCPGateToolAudit too: a daily limit is shared by several processes,
    and survives a restart, only through the calls they report.
    """

    def __init__(
        self,
        verifier: "MCPGateVerifier",
        *,
        cache_file: Optional[str] = "mcp_gate_policy.json",
        fail_open: bool = False,
        poll_interval: float = 15.0,
        max_cache_age: Optional[float] = None,
        report: bool = True,
    ):
        self.verifier = verifier
        self.audience = str(verifier.audience if not isinstance(verifier.audience, list) else verifier.audience[0])
        self.cache_file = cache_file
        self.fail_open = fail_open
        self.poll_interval = poll_interval
        self.max_cache_age = max_cache_age
        self.report_enabled = report
        # {"approved", "pending", "rejected": set, "access": dict | None, "etag", "received_at"}
        self._policy: Optional[dict] = None
        self._policy_source: Optional[str] = None  # "feed" | "cache"
        self.quotas = ToolQuotas()
        self._to_report: dict[str, dict] = {}     # hash -> definition, waiting to be sent
        self._reported: set[str] = set()          # hashes MCP Gate already acknowledged
        self._task: Optional[asyncio.Task] = None
        self._wake: Optional[asyncio.Event] = None
        self._first_poll_done = False
        self._closed_logged = False
        self._load_cache()

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> str:
        """``feed`` (a list from MCP Gate), ``cache`` (the cached list; MCP Gate not answered yet), ``open`` (no
        list, fail_open) or ``closed`` (no list: every tool hidden)."""
        if self._policy is not None:
            return self._policy_source or "feed"
        return "open" if self.fail_open else "closed"

    @property
    def access_policy(self) -> Optional[dict]:
        """The tool access policy in use (#37), or None when MCP Gate sent none (no list yet, or MCP Gate < 1.6)."""
        return self._policy.get("access") if self._policy is not None else None

    def access(self, tool: str, claims: Optional[Mapping[str, Any]]) -> dict:
        """The access verdict for an approved tool and the caller's token claims (allowed without a policy)."""
        policy = self.access_policy
        if policy is None:
            return _access_verdict(ACCESS_ALLOWED, "ok")
        return evaluate_access(policy, claims or {}, tool, approved=True, now=time.time())

    def is_allowed(self, digest: str) -> bool:
        if self._policy is None:
            return self.fail_open
        return digest in self._policy["approved"]

    def _is_known(self, digest: str) -> bool:
        if digest in self._reported:
            return True
        policy = self._policy
        return policy is not None and any(digest in policy[k] for k in ("approved", "pending", "rejected"))

    def _note(self, tool: Any) -> Optional[str]:
        """Hash one tool and queue it for a report when MCP Gate does not know it. Returns the hash (None when the
        definition cannot be hashed, which is then never allowed)."""
        try:
            definition = mcp_tool_dict(tool)
            digest = tool_hash(definition)
        except (TypeError, ValueError) as e:
            logger.warning("Tool %r cannot be pinned (%s); it stays hidden", getattr(tool, "name", "?"), e)
            return None
        if self.report_enabled and not self._is_known(digest) and digest not in self._to_report:
            self._to_report[digest] = definition
            if self._wake is not None:
                self._wake.set()
        return digest

    def _log_closed(self) -> None:
        if self._policy is None and not self.fail_open and not self._closed_logged:
            self._closed_logged = True
            logger.warning(
                "MCP Gate tool pinning: no approved tool list yet (the policy feed at %s/oauth/policy has not "
                "answered and there is no usable cache at %s), so every tool is hidden until it does "
                "(closed by default; fail_open=True lists them instead)", self.verifier.center, self.cache_file)

    # ------------------------------------------------------------------ middleware hooks
    @staticmethod
    def _token_claims() -> Optional[dict]:
        """The verified access token's claims for the current request (None without one)."""
        try:
            from fastmcp.server.dependencies import get_access_token

            token = get_access_token()
        except Exception:
            return None
        return dict(token.claims or {}) if token is not None else None

    def _is_mcp_gate_probe(self, claims: Optional[dict] = None) -> bool:
        """A short-lived token MCP Gate signed for its own tools/list (scanner, refresh, "Inspect as"): it is shown
        every tool, approved or not and whatever the access rules, so the console records the server's real list.
        Calls stay refused."""
        claims = self._token_claims() if claims is None else claims
        return bool(claims and claims.get(PROBE_CLAIM) is True)

    async def on_list_tools(self, context, call_next):
        tools = await call_next(context)
        await self._ensure_started()
        claims = self._token_claims()
        server = context.fastmcp_context.fastmcp if context.fastmcp_context is not None else None
        if self._is_mcp_gate_probe(claims):
            for tool in tools:
                self._note(await _as_listed(server, tool, context))
            return tools
        self._log_closed()
        visible = []
        for tool in tools:
            digest = self._note(await _as_listed(server, tool, context))
            if digest is not None and self.is_allowed(digest) and \
                    self.access(tool.name, claims)["decision"] != ACCESS_HIDDEN:
                visible.append(tool)
        return visible

    async def on_call_tool(self, context, call_next):
        await self._ensure_started()
        self._log_closed()
        name = context.message.name
        fastmcp_context = context.fastmcp_context
        if fastmcp_context is None:
            raise ToolError(NOT_AVAILABLE.format(name=name))
        meta = getattr(context.message, "meta", None)
        if _requested_version is not None:
            version = _requested_version(meta)
        elif meta and isinstance(meta, Mapping) and meta.get("fastmcp"):
            raise _refused(NOT_AVAILABLE.format(name=name), "denied", "not_approved")  # cannot tell which version
        else:
            version = None
        tool = await fastmcp_context.fastmcp.get_tool(name, version=version)
        if tool is None:
            raise _refused(NOT_AVAILABLE.format(name=name), "not_found")
        digest = self._note(await _as_listed(fastmcp_context.fastmcp, tool, context))
        if digest is None or not self.is_allowed(digest):
            logger.warning("Refused a call to tool %r: its definition (%s) is not approved in MCP Gate (%s)",
                           name, (digest or "unhashable")[:12], self.state)
            raise _refused(NOT_AVAILABLE.format(name=name), "denied", "not_approved")
        claims = self._token_claims()
        verdict = self.access(name, claims)
        if verdict["decision"] == ACCESS_HIDDEN:
            logger.warning("Refused a call to tool %r for client %s: %s %s", name, (claims or {}).get("client_id"),
                           verdict["reason"], ", ".join(verdict["rule_ids"]))
            raise _refused(NOT_AVAILABLE.format(name=name), "denied", verdict["reason"])
        if verdict["decision"] == ACCESS_NEEDS_SCOPE:
            logger.info("Refused a call to tool %r for client %s: needs scope %r", name,
                        (claims or {}).get("client_id"), verdict["challenge"])
            raise _refused(scope_refusal(name, verdict["challenge"], claims), "denied", verdict["reason"])
        full = self.quotas.take((self._policy or {}).get("quotas") or [], claims or {}, name)
        if full is not None:
            logger.info("Refused a call to tool %r for client %s: %s", name, (claims or {}).get("client_id"), full)
            raise _refused(full, "denied", "quota_exceeded")
        return await call_next(context)

    # ------------------------------------------------------------------ background sync
    async def _ensure_started(self) -> None:
        if not self._first_poll_done:
            # The first request waits for one answer (or failure), so a server that just started with MCP Gate up
            # serves its approved tools at once instead of hiding them until the first background poll
            self._first_poll_done = True
            try:
                await self.poll_policy()
            except Exception as e:
                logger.warning("MCP Gate tool policy feed unreachable (%s); using %s", e, self.state)
        if self._task is None or self._task.done():
            self._wake = asyncio.Event()
            if self._to_report:
                self._wake.set()
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def _run(self) -> None:
        next_poll = time.monotonic() + self.poll_interval
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=max(0.5, next_poll - time.monotonic()))
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            try:
                if self._to_report:
                    await self.flush_reports()
                    next_poll = 0.0  # a report may have changed the policy: read it now
                if time.monotonic() >= next_poll:
                    await self.poll_policy()
                    next_poll = time.monotonic() + self.poll_interval
            except Exception as e:  # keep the loop alive; the next tick retries
                logger.warning("MCP Gate tool policy sync failed: %s", e)
                next_poll = time.monotonic() + self.poll_interval

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def sync_once(self) -> None:
        """Send pending reports and read the feed right now (tests, startup hooks)."""
        await self.flush_reports()
        await self.poll_policy()

    async def poll_policy(self) -> None:
        form = {"features": FEATURES}
        if self._policy is not None and self._policy_source == "feed":
            form["etag"] = self._policy["etag"]
        reported = self.quotas.reported()  # before asking: these calls are in the usage MCP Gate answers with
        data = await self.verifier._post("/oauth/policy", form)
        self.quotas.sync(data.get("quota_usage"), reported)
        if data.get("unchanged") and self._policy is not None and self._policy_source == "feed":
            return
        policy = self._parse(data, origin="feed")
        was_closed = self._policy is None
        self._policy, self._policy_source = policy, "feed"
        self._reported -= policy["approved"] | policy["pending"] | policy["rejected"]
        if was_closed:
            self._closed_logged = False
            logger.info("MCP Gate tool policy received: %d approved definition(s), %s", len(policy["approved"]),
                        _describe_access(policy["access"]))
        self._write_cache()

    async def flush_reports(self) -> None:
        if not self._to_report:
            return
        batch = dict(list(self._to_report.items())[:200])
        tools = [{**definition, "hash": digest} for digest, definition in batch.items()]
        data = await self.verifier._post("/oauth/tool-report", {"tools": json.dumps(tools, ensure_ascii=False)})
        for digest in batch:
            self._to_report.pop(digest, None)
        self._reported.update(item["hash"] for item in data.get("recorded", []) if isinstance(item, dict))
        for name in data.get("hash_mismatch", []):
            logger.warning("MCP Gate hashes tool %r differently: this file's pin definition is out of date", name)
        for item in data.get("invalid", []):
            logger.warning("MCP Gate refused the definition of tool %r: %s", item.get("name"), item.get("reason"))

    # ------------------------------------------------------------------ parsing and the cache file
    def _parse(self, data: Any, *, origin: str) -> dict:
        if not isinstance(data, dict):
            raise PolicyUnavailable(f"{origin}: not a JSON object")
        if data.get("hash_version") != HASH_VERSION:
            raise PolicyUnavailable(f"{origin}: hash version {data.get('hash_version')!r}, this file pins with "
                                    f"version {HASH_VERSION}; update mcp_gate_hooks.py")
        if not _same_audience(data.get("audience"), self.audience):
            raise PolicyUnavailable(f"{origin}: written for audience {data.get('audience')!r}, "
                                    f"this server is {self.audience!r}")
        tools = data.get("tools") if origin == "feed" else data
        if not isinstance(tools, dict):
            raise PolicyUnavailable(f"{origin}: no tool lists")
        lists = {}
        for key in ("approved", "pending", "rejected"):
            values = tools.get(key, [])
            if not isinstance(values, list) or not all(isinstance(v, str) and _HEX64.match(v) for v in values):
                raise PolicyUnavailable(f"{origin}: {key} is not a list of hashes")
            lists[key] = set(values)
        access = self._parse_access(data.get("access") if origin == "cache" else data, origin=origin)
        quotas = self._parse_quotas(data, origin=origin)
        etag = data.get("etag")
        received = data.get("received_at") if origin == "cache" else time.time()
        return {**lists, "access": access, "quotas": quotas, "etag": etag if isinstance(etag, str) else None,
                "received_at": float(received) if isinstance(received, (int, float)) else 0.0}

    @staticmethod
    def _parse_quotas(data: dict, *, origin: str) -> list:
        """The quotas of a feed answer or the cache; none from an MCP Gate older than 1.7. Refused as a whole when this
        file cannot apply them exactly, like the access policy."""
        version = data.get("quotas_version")
        if version is None:
            return []
        if version != QUOTAS_VERSION:
            raise PolicyUnavailable(f"{origin}: quotas version {version!r}, this file applies version "
                                    f"{QUOTAS_VERSION}; update mcp_gate_hooks.py")
        quotas = data.get("quotas")
        if not isinstance(quotas, list) or not all(map(_is_quota, quotas)):
            raise PolicyUnavailable(f"{origin}: malformed quotas")
        return quotas

    @staticmethod
    def _parse_access(data: Any, *, origin: str) -> Optional[dict]:
        """The access policy of a feed answer (format 2) or of the cache's ``access`` entry; None for a format 1
        answer (MCP Gate < 1.6) or a cache without one. Anything else this file cannot apply exactly is refused,
        so the previous policy (or none: closed) stays in force rather than a partial one."""
        if origin == "feed":
            fmt = data.get("format", 1)
            if fmt == 1:
                return None
            if fmt != 2:
                raise PolicyUnavailable(f"feed: format {fmt!r}; update mcp_gate_hooks.py")
        elif data is None:
            return None
        if not isinstance(data, dict):
            raise PolicyUnavailable(f"{origin}: access policy is not an object")
        if data.get("rules_version") != RULES_VERSION:
            raise PolicyUnavailable(f"{origin}: rules version {data.get('rules_version')!r}, this file applies "
                                    f"version {RULES_VERSION}; update mcp_gate_hooks.py")
        unscoped, tool_scopes, rules = data.get("unscoped_tools"), data.get("tool_scopes"), data.get("rules")
        if not isinstance(unscoped, str) or not isinstance(tool_scopes, dict) or not isinstance(rules, list) or \
                not all(isinstance(v, dict) for v in tool_scopes.values()) or \
                not all(isinstance(r, dict) for r in rules):
            raise PolicyUnavailable(f"{origin}: malformed access policy")
        return {"rules_version": RULES_VERSION, "unscoped_tools": unscoped, "tool_scopes": tool_scopes,
                "rules": rules}

    def _load_cache(self) -> None:
        if not self.cache_file or not os.path.exists(self.cache_file):
            return
        try:
            with open(self.cache_file, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or data.get("format") not in (1, CACHE_FORMAT):
                raise PolicyUnavailable("cache: unknown format")
            if str(data.get("issuer", "")).rstrip("/") != self.verifier.center:
                raise PolicyUnavailable(f"cache: written for issuer {data.get('issuer')!r}")
            policy = self._parse(data, origin="cache")
            if self.max_cache_age is not None and time.time() - policy["received_at"] > self.max_cache_age:
                raise PolicyUnavailable("cache: older than max_cache_age")
        except (OSError, ValueError, PolicyUnavailable) as e:
            logger.warning("Ignoring the MCP Gate tool policy cache %s: %s", self.cache_file, e)
            return
        self._policy, self._policy_source = policy, "cache"
        self._policy["etag"] = None  # never send a cached etag: the feed answers in full once
        logger.info("MCP Gate tool policy loaded from %s: %d approved definition(s), %s", self.cache_file,
                    len(policy["approved"]), _describe_access(policy["access"]))

    def _write_cache(self) -> None:
        """Replace the cache file atomically: write a private temporary file in the same directory, fsync, rename."""
        if not self.cache_file or self._policy is None:
            return
        policy = self._policy
        data = {"format": CACHE_FORMAT, "hash_version": HASH_VERSION, "issuer": self.verifier.center,
                "audience": self.audience, "etag": policy["etag"], "received_at": policy["received_at"],
                "approved": sorted(policy["approved"]), "pending": sorted(policy["pending"]),
                "rejected": sorted(policy["rejected"]), "access": policy["access"],
                "quotas_version": QUOTAS_VERSION, "quotas": policy["quotas"]}
        directory = os.path.dirname(os.path.abspath(self.cache_file))
        fd, tmp = tempfile.mkstemp(prefix=".mcp_gate_policy.", suffix=".tmp", dir=directory)  # mode 600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.cache_file)
        except OSError as e:
            logger.warning("Could not write the MCP Gate tool policy cache %s: %s", self.cache_file, e)
            try:
                os.unlink(tmp)
            except OSError:
                pass


# ====================================================================== step-up gate (#37)
# MCPGateToolPinning refuses a call that needs more scope with a tool error, which travels inside an HTTP 200: no MCP
# client re-authorizes on that. Clients ask the user for more scope only on a real HTTP 403 with
# ``WWW-Authenticate: Bearer error="insufficient_scope", scope="..."`` (RFC 6750 section 3.1, MCP authorization
# "step-up"), and that answer must be chosen before FastMCP starts its response. MCPGateScopeGate is the small ASGI
# middleware that does it, in front of the same middleware and with the same evaluator.
STEP_UP_MAX_BODY = 4 * 1024 * 1024  # larger tools/call bodies are passed through; the FastMCP middleware still refuses
INSUFFICIENT_SCOPE_CODE = -32001     # JSON-RPC error code in the 403 body (implementation-defined range)
_SCOPE_TOKEN = re.compile(r"^[\x21\x23-\x5b\x5d-\x7e]+$")  # RFC 6749 scope-token: fits a quoted challenge
_NEVER_CHALLENGED = {"offline_access"}  # MCP 2026-07-28: never put in a challenge


def _quoted(text: str) -> str:
    """Text that fits an RFC 6750 quoted header value: printable ASCII without '"' and '\\' ('?' for the rest)."""
    return "".join(c if " " <= c <= "~" and c not in '"\\' else "?" for c in text)


def resource_metadata_url(resource: str) -> str:
    """RFC 9728 metadata URL of a resource, as FastMCP serves it: /.well-known/oauth-protected-resource + path."""
    parts = urlsplit(resource)
    path = parts.path if parts.path != "/" else ""
    return f"{parts.scheme}://{parts.netloc}/.well-known/oauth-protected-resource{path}"


def _asgi_claims(scope: Mapping[str, Any]) -> Optional[dict]:
    """Claims of the access token FastMCP's authentication middleware verified for this request (None without)."""
    token = getattr(scope.get("user"), "access_token", None)
    claims = getattr(token, "claims", None)
    return dict(claims) if isinstance(claims, Mapping) else None


class MCPGateScopeGate:
    """ASGI middleware: answer a ``tools/call`` that only lacks a scope with HTTP 403 ``insufficient_scope``.

    Add it to the server's HTTP app next to MCPGateToolPinning (FastMCP places it after its own authentication, so
    the verified token is known)::

        from starlette.middleware import Middleware
        mcp.run(transport="http", middleware=[Middleware(MCPGateScopeGate, pinning=pinning, server=mcp)])

    For each POST it reads the JSON-RPC body (up to ``max_body`` bytes) before the app runs. When the body is a
    ``tools/call`` of an approved tool whose only obstacle is a missing scope (the access verdict ``needs_scope``), it
    answers ``403`` with ``WWW-Authenticate: Bearer error="insufficient_scope", scope="...", resource_metadata="...",
    error_description="..."`` and a JSON-RPC error carrying the same readable reason. Everything else is replayed to
    the app unchanged: other methods, a tool that does not exist, is not approved or is hidden by a rule (refused by
    the FastMCP middleware exactly as before, so nothing is revealed), MCP Gate's probe tokens, a token without the
    server's required scopes (FastMCP answers that itself), larger bodies, and every GET (the SSE stream) or DELETE.
    The gate never touches a response the app has started, so streamed answers pass through as they are.

    A legacy JSON-RPC batch is refused only when every message is a ``tools/call`` needing the same scope; any other
    batch is passed through and the middleware refuses call by call.

    ``challenge_includes_token_scopes`` (default False) also puts the token's current scopes in the challenge. By
    default the challenge names only the scope the tool needs, as MCP 2026-07-28 and RFC 6750 section 3.1 define it:
    the client re-authorizes with the union of that and what it holds (Claude Code, FastMCP's client_credentials
    client and claude.ai all do). Set it to True for a client that *replaces* its scopes with the challenge (the
    approach MCP 2025-11-25 recommends to servers for such clients), at the cost of a challenge that lists scopes the
    token already has as "required" (Claude Code with a personal access token shows that list).

    The reason text (``scope_refusal``) says what this kind of token can do: a personal access token cannot gain
    scopes (issue a new one), a client_credentials client asks for the scope (or an admin allows it), a user signs in
    again. A client that never steps up shows that text.
    """

    def __init__(
        self,
        app: Any,
        *,
        pinning: "MCPGateToolPinning",
        server: Any,
        challenge_includes_token_scopes: bool = False,
        max_body: int = STEP_UP_MAX_BODY,
        resource_metadata: Optional[str] = None,
        audit: Optional["MCPGateToolAudit"] = None,
    ):
        self.app = app
        self.audit = audit
        self.pinning = pinning
        self.server = server
        self.challenge_includes_token_scopes = challenge_includes_token_scopes
        self.max_body = max_body
        self.resource_metadata = resource_metadata or resource_metadata_url(pinning.audience)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        claims = _asgi_claims(scope)
        if claims is None or claims.get(PROBE_CLAIM) is True or not self._has_required_scopes(claims):
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers") or []}
        method = headers.get(b"mcp-method")
        if method is not None and method.strip() != b"tools/call":
            await self.app(scope, receive, send)  # MCP 2026-07-28 names the method: no need to read the body
            return
        try:
            if int(headers.get(b"content-length", b"0")) > self.max_body:
                await self.app(scope, receive, send)
                return
        except ValueError:
            pass
        messages, complete = await self._read(receive)
        refusal = None
        if complete:
            body = b"".join(m.get("body", b"") for m in messages if m.get("type") == "http.request")
            refusal = await self._refusal(body, claims)
        if refusal is None:
            await self.app(scope, _replay(messages, receive), send)
            return
        if self.audit is not None:
            for _, name in refusal[0]:
                self.audit.record(claims, name, "denied", "missing_scope")
        await self._challenge(send, claims, *refusal)

    def _has_required_scopes(self, claims: Mapping[str, Any]) -> bool:
        required = getattr(getattr(self.server, "auth", None), "required_scopes", None) or []
        return set(required) <= _token_scopes(claims)

    async def _read(self, receive) -> tuple:
        """The request's ASGI messages up to max_body bytes; complete=False when the body is larger (or the client
        went away), in which case the rest is left to the app."""
        messages, size = [], 0
        while True:
            message = await receive()
            messages.append(message)
            if message.get("type") != "http.request":
                return messages, False
            size += len(message.get("body", b""))
            if size > self.max_body:
                return messages, False
            if not message.get("more_body"):
                return messages, True

    async def _refusal(self, body: bytes, claims: Mapping[str, Any]) -> Optional[tuple]:
        """(calls [(id, name)], scope, batch) when every call in the body only lacks the same scope, else None."""
        try:
            data = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return None
        batch = isinstance(data, list)
        messages = data if batch else [data]
        if not messages or not all(isinstance(m, dict) and m.get("method") == "tools/call" for m in messages):
            return None
        calls, needed = [], set()
        for message in messages:
            params = message.get("params")
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return None
            verdict = await self._verdict(params, claims)
            if verdict is None or verdict["decision"] != ACCESS_NEEDS_SCOPE:
                return None
            calls.append((message.get("id"), params["name"]))
            needed.add(verdict["challenge"])
        if len(needed) != 1:
            return None
        scope = needed.pop()
        if not isinstance(scope, str) or not _SCOPE_TOKEN.match(scope):
            return None  # cannot be written in a challenge; the middleware's tool error still names it
        return calls, scope, batch

    async def _verdict(self, params: Mapping[str, Any], claims: Mapping[str, Any]) -> Optional[dict]:
        """The access verdict for an approved tool of this server; None when the tool is unknown or not approved."""
        pinning = self.pinning
        await pinning._ensure_started()
        meta = params.get("_meta")
        meta = meta if isinstance(meta, Mapping) else None
        if _requested_version is not None:
            version = _requested_version(meta)
        elif meta and meta.get("fastmcp"):
            return None
        else:
            version = None
        try:
            tool = await self.server.get_tool(params["name"], version=version)
        except Exception:
            return None
        if tool is None:
            return None
        digest = pinning._note(await _as_listed(self.server, tool))
        if digest is None or not pinning.is_allowed(digest):
            return None
        return pinning.access(params["name"], claims)

    async def _challenge(self, send, claims: Mapping[str, Any], calls: list, scope: str, batch: bool) -> None:
        reason = scope_refusal(calls[0][1], scope, claims)
        scopes = [scope]
        if self.challenge_includes_token_scopes:
            held = sorted(s for s in _token_scopes(claims)
                          if s != scope and s not in _NEVER_CHALLENGED and _SCOPE_TOKEN.match(s))
            scopes = held + [scope]
        challenge = (f'Bearer error="insufficient_scope", scope="{" ".join(scopes)}", '
                     f'resource_metadata="{_quoted(self.resource_metadata)}", error_description="{_quoted(reason)}"')
        errors = [{"jsonrpc": "2.0", "id": request_id,
                   "error": {"code": INSUFFICIENT_SCOPE_CODE, "message": scope_refusal(name, scope, claims),
                             "data": {"error": "insufficient_scope", "scope": scope}}}
                  for request_id, name in calls]
        body = json.dumps(errors if batch else errors[0], ensure_ascii=False).encode("utf-8")
        logger.info("Step-up challenge for tool %r, client %s: needs scope %r", calls[0][1], claims.get("client_id"),
                    scope)
        await send({"type": "http.response.start", "status": 403, "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"www-authenticate", challenge.encode("ascii")),
        ]})
        await send({"type": "http.response.body", "body": body})


# ====================================================================== tool call reports (#41)
CALLS_PER_REPORT = 500      # MCP Gate's limit per report
OLD_MCP_GATE_RETRY = 300.0  # seconds between attempts while MCP Gate has no /oauth/calls (older than 1.7)
_OUTCOME = "_mcp_gate_outcome"


def _refused(message: str, outcome: str, reason: Optional[str] = None) -> ToolError:
    """The ToolError a refused call gets, carrying what MCPGateToolAudit records. The caller sees only the message."""
    error = ToolError(message)
    setattr(error, _OUTCOME, (outcome, reason))
    return error


def _call_outcome(error: BaseException) -> tuple:
    """(outcome, reason) of a call that raised. The reason is a class name, never the message, which may quote data."""
    marked = getattr(error, _OUTCOME, None)
    if marked is not None:
        return marked
    if isinstance(error, asyncio.CancelledError):
        return "cancelled", None
    if isinstance(error, NotFoundError):
        return "not_found", None
    if isinstance(error, ValidationError):
        return "invalid_arguments", None
    cause = error.__cause__ or error
    while type(cause).__name__.startswith("_") and cause.__cause__ is not None:
        cause = cause.__cause__  # FastMCP wraps some of a tool's exceptions in a private class
    return "error", type(cause).__name__


class MCPGateToolAudit(Middleware):
    """Report every tool call to MCP Gate: tool, caller's token id, outcome, a reason code, start time, duration.

    Put it FIRST in the middleware list, so it also sees the calls MCPGateToolPinning refuses, and give it to
    MCPGateScopeGate (``audit=``), which answers step-up challenges before any middleware runs::

        audit = MCPGateToolAudit(verifier)
        mcp = FastMCP(..., middleware=[audit, pinning])
        Middleware(MCPGateScopeGate, pinning=pinning, server=mcp, audit=audit)

    Arguments, results and error messages are never recorded. Calls are sent in the background every
    ``flush_interval`` seconds with the verifier's resource-server client, so a tool call never waits for MCP Gate.

    While MCP Gate cannot be reached, up to ``queue_size`` calls wait in memory; beyond that the oldest are dropped
    and MCP Gate is told how many. Set ``spool_file`` to also keep the waiting calls in a file (mode 600), so they
    survive a restart; each server process needs its own file. Call ``await audit.close()`` when the server shuts
    down to send what is left.

    An MCP Gate older than 1.7 has no endpoint for this: that is logged once, and tried again every few minutes.
    """

    def __init__(
        self,
        verifier: "MCPGateVerifier",
        *,
        flush_interval: float = 10.0,
        queue_size: int = 10_000,
        spool_file: Optional[str] = None,
    ):
        self.verifier = verifier
        self.flush_interval = flush_interval
        self.queue_size = queue_size
        self.spool_file = spool_file
        self.dropped = 0                            # discarded, not reported to MCP Gate yet
        self._queue: deque = deque()                # calls waiting to be sent, oldest first
        self._sending: list = []                    # the batch taken from the queue, until MCP Gate has it
        self._counted: dict = {}                    # call_id -> _CountedCall, for calls that used a daily quota
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()                 # one flush at a time
        self._old_mcp_gate = False
        self._spool = None
        self._spool_lines = 0
        if spool_file:
            self._open_spool()

    # ------------------------------------------------------------------ middleware hooks
    async def on_request(self, context, call_next):
        self._ensure_running()  # any request starts the sender: calls left by the previous run may be waiting
        return await call_next(context)

    async def on_call_tool(self, context, call_next):
        started, clock = time.time(), time.perf_counter()
        outcome, reason = "ok", None
        counted = _CountedCall()
        current = _current_call.set(counted)
        try:
            result = await call_next(context)
            if getattr(result, "is_error", False):
                outcome = "error"
            return result
        except BaseException as e:
            outcome, reason = _call_outcome(e)
            raise
        finally:
            _current_call.reset(current)
            self.record(MCPGateToolPinning._token_claims(), context.message.name, outcome, reason, started_at=started,
                        duration_ms=round((time.perf_counter() - clock) * 1000), counted=counted)

    def record(self, claims: Optional[Mapping[str, Any]], tool: str, outcome: str, reason: Optional[str] = None, *,
               started_at: Optional[float] = None, duration_ms: int = 0,
               counted: Optional[_CountedCall] = None) -> None:
        """Queue one call. A call without an MCP Gate token has no caller to record and is left out."""
        jti = (claims or {}).get("jti")
        if not jti or claims.get(PROBE_CLAIM) is True:
            return
        call = {"call_id": uuid.uuid4().hex, "jti": jti, "tool": tool[:128], "outcome": outcome,
                "started_at": round(time.time() if started_at is None else started_at, 3), "duration_ms": duration_ms}
        if reason:
            call["reason"] = reason[:64]
        if counted is not None and counted.counts:
            self._counted[call["call_id"]] = counted
        self._queue.append(call)
        self._write_spool(call)
        self._trim()
        self._ensure_running()

    def _trim(self) -> None:
        gone = []
        while len(self._queue) > self.queue_size:
            gone.append(self._queue.popleft()["call_id"])
        if gone:
            self._settle(gone, "lost")
            if not self.dropped:
                logger.warning("MCP Gate tool audit: more than %d calls are waiting; dropping the oldest",
                               self.queue_size)
            self.dropped += len(gone)
            self._write_spool({"gone": gone, "dropped": self.dropped})

    def _settle(self, call_ids, state: str) -> None:
        for call_id in call_ids:
            counted = self._counted.pop(call_id, None)
            if counted is not None:
                counted.state = state

    # ------------------------------------------------------------------ sending
    def _ensure_running(self) -> None:
        if self._task is None or self._task.done():
            try:
                self._task = asyncio.get_running_loop().create_task(self._run())
            except RuntimeError:
                pass  # no loop yet; the next request starts it

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(OLD_MCP_GATE_RETRY if self._old_mcp_gate else self.flush_interval)
            try:
                await self.flush()
            except Exception as e:  # keep the loop alive; the calls are still queued
                logger.warning("MCP Gate tool call report failed, %d call(s) waiting: %s", len(self._queue), e)

    async def flush(self) -> None:
        """Send everything that is waiting. Raises when MCP Gate cannot take it; nothing is lost then."""
        async with self._lock:
            while self._queue or self.dropped:
                batch = [self._queue.popleft() for _ in range(min(CALLS_PER_REPORT, len(self._queue)))]
                self._sending = batch
                delivered = False
                try:
                    delivered = await self._send(batch, self.dropped)
                finally:
                    self._sending = []
                    if not delivered:  # also when cancelled: sending a call twice is safe, MCP Gate knows its call_id
                        self._queue.extendleft(reversed(batch))
                        self._trim()
                if not delivered:
                    return
                if self._queue:
                    self._write_spool({"gone": [call["call_id"] for call in batch], "dropped": self.dropped})
                elif self._spool is not None:
                    self._rewrite_spool()

    async def _send(self, batch: list, dropped: int) -> bool:
        """True when MCP Gate has the batch (or will never take it), False to keep it for later."""
        try:
            answer = await self.verifier._post("/oauth/calls", {"calls": json.dumps(batch), "dropped": str(dropped)})
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (404, 405):
                if not self._old_mcp_gate:
                    self._old_mcp_gate = True
                    logger.warning("MCP Gate at %s does not take tool call reports (older than 1.7)",
                                   self.verifier.center)
                return False
            if e.response.status_code not in (400, 413):
                raise
            # The report itself is wrong: sending it again would block every later call behind it
            logger.error("MCP Gate refused a report of %d tool call(s), dropping it: %s", len(batch),
                         e.response.text[:300])
            self._settle([call["call_id"] for call in batch], "lost")
            self.dropped = self.dropped + len(batch) if batch else 0
            return True
        self._old_mcp_gate = False
        self.dropped -= dropped
        self._settle(answer.get("unknown") or [], "lost")
        self._settle([call["call_id"] for call in batch], "reported")
        if answer.get("unknown"):
            logger.warning("MCP Gate does not know the token of %d reported tool call(s)", len(answer["unknown"]))
        return True

    async def close(self) -> None:
        """Stop the background task and send what is waiting (once; with a spool file the rest is kept)."""
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        try:
            await self.flush()
        except Exception as e:
            logger.warning("MCP Gate tool call report failed at shutdown, %d call(s) not sent: %s",
                           len(self._queue), e)
        if self._spool is not None:
            self._spool.close()
            self._spool = None

    # ------------------------------------------------------------------ the spool file
    # A journal of JSON lines: a call when it is queued; {"gone": [call_id], "dropped": n} when calls were delivered
    # or discarded, with the number of discarded calls MCP Gate has not been told about.
    def _open_spool(self) -> None:
        calls = {}
        try:
            with open(self.spool_file, encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        if "gone" in entry:
                            for call_id in entry["gone"]:
                                calls.pop(call_id, None)
                            self.dropped = int(entry["dropped"])
                        else:
                            calls[entry["call_id"]] = entry
                    except (ValueError, KeyError, TypeError):
                        continue  # a line cut short by a crash
        except FileNotFoundError:
            pass
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("MCP Gate tool audit: cannot read %s: %s", self.spool_file, e)
        self._queue.extend(calls.values())
        self._rewrite_spool()
        self._trim()

    def _rewrite_spool(self) -> None:
        """Start the file again with only what is still waiting."""
        try:
            if self._spool is not None:
                self._spool.close()
                self._spool = None
            folder = os.path.dirname(os.path.abspath(self.spool_file))
            fd, temporary = tempfile.mkstemp(dir=folder, prefix=".mcp_gate_calls-")  # mode 600
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps({"gone": [], "dropped": self.dropped}) + "\n")
                f.writelines(json.dumps(call) + "\n" for call in (*self._sending, *self._queue))
            os.replace(temporary, self.spool_file)
            self._spool = open(self.spool_file, "a", encoding="utf-8", buffering=1)
            self._spool_lines = len(self._sending) + len(self._queue) + 1
        except OSError as e:
            self._spool_failed(e)

    def _write_spool(self, entry: dict) -> None:
        if self._spool is None:
            return
        try:
            self._spool.write(json.dumps(entry) + "\n")
            self._spool_lines += 1
        except OSError as e:
            self._spool_failed(e)
            return
        if self._spool_lines > 2 * (self.queue_size + CALLS_PER_REPORT):  # mostly history: it must not grow for ever
            self._rewrite_spool()

    def _spool_failed(self, error: OSError) -> None:
        self._spool = None
        logger.error("MCP Gate tool audit: cannot write %s (%s); waiting calls are kept in memory only",
                     self.spool_file, error)


def _replay(messages: list, receive):
    """An ASGI receive that first returns the messages already read, then the rest of the request."""
    pending = list(messages)

    async def replay():
        if pending:
            return pending.pop(0)
        return await receive()
    return replay


def _describe_access(access: Optional[dict]) -> str:
    if access is None:
        return "no access rules (MCP Gate sent none: older than 1.6)"
    return f"{len(access['rules'])} access rule(s), {len(access['tool_scopes'])} scoped tool(s)"
