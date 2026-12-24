"""Admin-console login: access token or API key -> stateless session cookie, plus the FastAPI guards.

The console signs in with an access token issued for this service (an MCP Gate
personal access token, or an OIDC access token) or with an API key (``FOLIO_API_KEYS``).
A token is verified ONCE, with the same offline verifier the REST API uses (signature,
issuer, audience, expiry), and must carry a ``sub`` and a ``jti``. Folders belong to the person: the owner key is ``"sub:<sub>"``
(src/auth/owner_key.py), so the console session sees exactly the folders every
token of that person sees over REST and MCP. The ``jti`` is kept to check the token
against MCP Gate's revocation list, and to claim folders the token still owns under
the pre-1.4.1 per-token key (src/adapter/folder_claim.py).

The session itself is a short HS256-signed JWT in an HttpOnly cookie::

    {typ: "rag-console-session", jti, sid, sub, scopes, adm?, iat, exp}       (a token)
    {typ: "rag-console-session", key, kfp, sid, scopes, adm, iat, exp}        (an API key)

It never contains (or echoes) the raw token or key. ``kfp`` is a fingerprint of the key:
replacing or removing the key in ``FOLIO_API_KEYS`` ends the sessions signed in with it. ``exp`` is the earlier of the token's
own expiry and ``now + auth.console.session_hours``. The session is stateless, but
every request re-checks its ``jti`` against MCP Gate's revocation list (when
``auth.revocation`` is enabled), so revoking the token in MCP Gate also ends the
console sessions created from it within a poll interval.

Guards:

- ``require_console_session`` — any valid session cookie, or ``Authorization:
  Bearer <PAT>`` (for scripts; verified the same way). Cookie-authenticated unsafe
  requests must also pass the CSRF check (``X-RAG-Console: 1`` and a same-origin
  ``Origin`` / ``Referer``): other localhost ports are same-site, so SameSite=Strict
  alone does not stop them.
- ``require_console_admin`` — the above plus admin rights: the admin scope
  (``rag:admin``), the admin role claim when ``auth.console.admin_claim`` is set (for
  example Keycloak's ``realm_access.roles`` containing ``folio-admin``), or an API key.

With ``auth.enabled: false`` the console runs in *open* (dev) mode: no login, every
request is treated as an admin that can see every folder; folders it creates are
owned by ``console``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import jwt
from fastapi import HTTPException, Request

from src.auth.api_keys import get_api_keys, owner_key_for_name
from src.auth.owner_key import TokenOwner, owner_key_for_sub
from src.auth.revocation import UNAVAILABLE, check_revoked
from src.log import get_auth_logger

logger = get_auth_logger()

COOKIE_NAME = "rag_console_session"
SESSION_TYP = "rag-console-session"
CSRF_HEADER = "X-RAG-Console"
SECRET_FILE_NAME = ".console_session_secret"
ENDED_FILE_NAME = ".console_ended_sessions"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# A pasted token larger than this is not an access token.
MAX_TOKEN_CHARS = 16384

# Human-readable explanations for the verifier's error codes (shown on the login screen).
_REJECTIONS: dict[str, str] = {
    "token_expired": "This token has expired. Issue a new one.",
    "wrong_audience": (
        "This token was issued for a different service (audience mismatch). "
        "Issue a token for Folio."
    ),
    "wrong_issuer": "This token was not issued by the issuer this server trusts.",
    "bad_signature": "The token's signature is invalid.",
    "unknown_signing_key": (
        "The token was signed with a key this server does not know "
        "(not issued by the trusted issuer, or its keys were rotated)."
    ),
    "malformed_token": "That is not a valid access token.",
    "missing_claim": "The token is missing a required claim.",
    "missing_jti": (
        "The token has no jti (token ID), which the console needs to check it against "
        "MCP Gate's revocation list. Use an MCP Gate personal access token."
    ),
    "missing_sub": (
        "The token has no subject (sub), so it belongs to no one and cannot own folders. "
        "Use an MCP Gate personal access token issued to your account."
    ),
    "insufficient_scope": "The token lacks a scope this server requires.",
    "jwks_unavailable": "Cannot reach the issuer to fetch its signing keys. Try again shortly.",
    "invalid_api_key": "That is not a valid API key.",
    "token_revoked": "This token has been revoked in MCP Gate. Issue a new one and sign in again.",
    "revocation_unavailable": (
        "Cannot confirm with MCP Gate that this token is still valid (its revocation feed is "
        "unreachable). Try again shortly."
    ),
    "invalid_token": "The token could not be verified.",
}


def _auth_error(status: int, code: str, description: Optional[str] = None) -> HTTPException:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return HTTPException(
        status_code=status,
        detail={"error": code, "error_description": description or _REJECTIONS.get(code, code)},
        headers=headers,
    )


@dataclass(frozen=True)
class ConsoleIdentity:
    """Who is using the console, resolved from a session cookie or a bearer PAT."""

    mode: str  # "token" (auth enabled) | "open" (auth disabled, dev mode)
    via: str  # "cookie" | "bearer" | "open"
    jti: Optional[str] = None
    sub: Optional[str] = None
    scopes: tuple[str, ...] = ()
    is_admin: bool = False
    expires_at: Optional[int] = None
    # The API key's name, for a caller signed in with a key (then jti and sub are None).
    api_key: Optional[str] = None

    @property
    def is_open(self) -> bool:
        return self.mode == "open"

    @property
    def owner_key(self) -> Optional[str]:
        """Folder owner key to scope queries by (``"sub:<sub>"``, ``"key:<name>"`` for an
        API key); None in open mode (every folder). Raises for a token identity without a
        sub — never None there, which would mean "every folder"."""
        if self.is_open:
            return None
        if self.api_key:
            return owner_key_for_name(self.api_key)
        return owner_key_for_sub(self.sub)

    @property
    def token_owner(self) -> Optional[TokenOwner]:
        """Owner + jti for claiming legacy folders; None in open mode and for an API key."""
        if self.is_open or self.api_key:
            return None
        return TokenOwner(owner_key=owner_key_for_sub(self.sub), sub=str(self.sub), jti=self.jti)

    def owns(self, folder_owner: Optional[str]) -> bool:
        """True when this identity may operate on a folder bound to ``folder_owner``.

        Fail-closed: an ownerless folder is nobody's (open mode excepted).
        """
        if self.is_open:
            return True
        if not self.sub and not self.api_key:
            return False
        return bool(folder_owner) and folder_owner == self.owner_key

    @property
    def jti_prefix(self) -> Optional[str]:
        return f"{self.jti[:8]}…" if self.jti else None

    @property
    def actor(self) -> str:
        """Audit name for changes made through the console (never the raw token)."""
        if self.is_open:
            return "console (open mode)"
        if self.api_key:
            return owner_key_for_name(self.api_key)
        return self.sub or (f"jti:{self.jti_prefix}" if self.jti else "console")

    def public_view(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "via": self.via,
            "jti_prefix": self.jti_prefix,
            "sub": self.sub,
            "scopes": list(self.scopes),
            "is_admin": self.is_admin,
            "expires_at": self.expires_at,
            "api_key": self.api_key,
        }


class EndedSessions:
    """Sessions signed out before they expired, remembered until they would have expired.

    A session is a stateless signed cookie, so signing out only cleared it from the
    browser: a copied cookie kept working for up to ``session_hours``. Each session now
    carries an id (``sid``); signing out records it here. The list is kept next to the
    session secret, so a restart does not bring signed-out sessions back.
    """

    def __init__(self, path: Optional[Path] = None, clock=time.time):
        self.path = path
        self.clock = clock
        self._lock = threading.Lock()
        self._ended: dict[str, int] = self._load()

    def _load(self) -> dict[str, int]:
        if self.path is None:
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {str(k): int(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception as e:  # unreadable file: start empty rather than refuse to boot
            logger.warning(f"Ignoring unreadable {self.path}: {e}")
            return {}

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self._ended, fh)
        os.replace(tmp, self.path)

    def end(self, sid: str, exp: int) -> None:
        now = int(self.clock())
        with self._lock:
            self._ended = {k: v for k, v in self._ended.items() if v > now}
            if int(exp) > now:
                self._ended[sid] = int(exp)
            self._save()

    def __contains__(self, sid: object) -> bool:
        exp = self._ended.get(sid) if isinstance(sid, str) else None
        return exp is not None and exp > int(self.clock())


@dataclass
class ConsoleAuth:
    """Console authentication state for one server instance."""

    enabled: bool
    verifier: Any = None  # McpGateTokenVerifier-compatible: async verify(token)
    secret: bytes = b""
    session_hours: float = 8.0
    secure_cookie: Any = "auto"  # True | False | "auto"
    admin_scope: str = "rag:admin"
    # Admin by role: the claim at this path (dotted, e.g. realm_access.roles) holds one of
    # admin_values. Off while admin_claim is empty.
    admin_claim: str = ""
    admin_values: tuple[str, ...] = ()
    clock: Any = field(default=time.time, repr=False)
    ended: Any = field(default=None, repr=False)  # EndedSessions

    def __post_init__(self):
        if self.ended is None:
            self.ended = EndedSessions(clock=self.clock)

    # -- identity ---------------------------------------------------------------

    def open_identity(self) -> ConsoleIdentity:
        return ConsoleIdentity(mode="open", via="open", is_admin=True)

    def has_admin_role(self, claims: Optional[dict]) -> bool:
        """True when ``auth.console.admin_claim`` is set and the token's claim holds an
        admin value (a list containing one, or a string equal to one)."""
        value = claim_at(claims or {}, self.admin_claim)
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return False
        return any(isinstance(v, str) and v in self.admin_values for v in value)

    def _identity(self, *, via: str, jti: str, sub: Optional[str], scopes, exp,
                  admin_role: bool = False) -> ConsoleIdentity:
        if not sub or not str(sub).strip():
            # The owner key is the sub: an identity without one could own nothing.
            raise _auth_error(401, "missing_sub")
        scopes = tuple(str(s) for s in (scopes or ()))
        return ConsoleIdentity(
            mode="token", via=via, jti=str(jti), sub=sub or None, scopes=scopes,
            is_admin=self.admin_scope in scopes or admin_role,
            expires_at=int(exp) if exp is not None else None,
        )

    def _key_identity(self, *, via: str, name: str, scopes, exp=None) -> ConsoleIdentity:
        return ConsoleIdentity(mode="token", via=via, api_key=name,
                               scopes=tuple(str(s) for s in (scopes or ())), is_admin=True,
                               expires_at=int(exp) if exp is not None else None)

    async def verify_pat(self, token: str) -> ConsoleIdentity:
        """Verify an access token or API key; raise 401/503 with a reason on failure."""
        token = (token or "").strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if not token:
            raise _auth_error(401, "login_required", "Paste an access token to sign in.")
        if len(token) > MAX_TOKEN_CHARS:
            raise _auth_error(401, "malformed_token")
        if self.verifier is None:
            raise _auth_error(503, "auth_not_configured", "Token verification is not configured.")
        result = await self.verifier.verify(token)
        if not result.valid:
            code = getattr(result, "error_code", None) or "invalid_token"
            logger.warning(f"Console token rejected: {code}")
            raise _auth_error(503 if code in ("jwks_unavailable", UNAVAILABLE) else 401, code)
        if getattr(result, "api_key", None):
            return self._key_identity(via="bearer", name=result.api_key, scopes=result.scopes)
        if not getattr(result, "jti", None):
            raise _auth_error(401, "missing_jti")
        return self._identity(via="bearer", jti=result.jti, sub=result.user_name,
                              scopes=result.scopes, exp=result.expires_at,
                              admin_role=self.has_admin_role(getattr(result, "claims", None)))

    # -- session cookie ---------------------------------------------------------

    def issue(self, ident: ConsoleIdentity) -> tuple[str, int]:
        """Sign a session for ``ident``; return (cookie value, exp epoch seconds)."""
        now = int(self.clock())
        exp = now + int(self.session_hours * 3600)
        if ident.expires_at is not None:
            exp = min(exp, int(ident.expires_at))
        payload = {
            "typ": SESSION_TYP,
            "sid": secrets.token_urlsafe(16),  # this session's own id, so signing out can end it
            "scopes": list(ident.scopes),
            "iat": now,
            "exp": exp,
        }
        if ident.api_key:
            keys = get_api_keys()
            payload.update(key=ident.api_key, adm=True,
                           kfp=keys.fingerprint(ident.api_key) if keys else None)
        else:
            payload.update(jti=ident.jti, sub=ident.sub)
            if ident.is_admin and self.admin_scope not in ident.scopes:
                payload["adm"] = True  # admin by role claim
        return jwt.encode(payload, self.secret, algorithm="HS256"), exp

    def read_session(self, value: str) -> ConsoleIdentity:
        """Decode a session cookie; raise 401 when it is invalid or expired."""
        try:
            claims = jwt.decode(
                value, self.secret, algorithms=["HS256"],
                options={"require": ["exp", "iat"], "verify_exp": False, "verify_iat": False},
            )
            # Expiry is checked against our own clock (testable; PyJWT uses wall time).
            if int(claims["exp"]) <= int(self.clock()):
                raise jwt.ExpiredSignatureError("expired")
        except jwt.ExpiredSignatureError:
            raise _auth_error(401, "session_expired", "Your console session has expired. Sign in again.")
        except jwt.PyJWTError:
            raise _auth_error(401, "invalid_session", "Your console session is not valid. Sign in again.")
        invalid = _auth_error(401, "invalid_session", "Your console session is not valid. Sign in again.")
        # A session without an id predates sign-out tracking and could never be ended.
        if claims.get("typ") != SESSION_TYP or not claims.get("sid"):
            raise invalid
        if claims["sid"] in self.ended:
            raise _auth_error(401, "session_ended", "You signed out of this session. Sign in again.")
        if claims.get("key"):
            # Still a configured key, and the same one: replacing or removing it ends the session.
            keys = get_api_keys()
            kfp = keys.fingerprint(str(claims["key"])) if keys else None
            if not kfp or not hmac.compare_digest(kfp, str(claims.get("kfp") or "")):
                raise invalid
            return self._key_identity(via="cookie", name=str(claims["key"]),
                                      scopes=claims.get("scopes") or (), exp=claims["exp"])
        # A token session without a jti or a sub has no owner key.
        if not claims.get("jti") or not claims.get("sub"):
            raise invalid
        return self._identity(via="cookie", jti=claims["jti"], sub=claims.get("sub"),
                              scopes=claims.get("scopes") or (), exp=claims["exp"],
                              admin_role=claims.get("adm") is True)

    def end_session(self, value: str) -> None:
        """Sign a session out for good: later requests with this cookie get 401."""
        try:
            claims = jwt.decode(value, self.secret, algorithms=["HS256"],
                                options={"verify_exp": False, "verify_iat": False})
        except jwt.PyJWTError:
            return  # not one of ours: nothing to end
        if claims.get("typ") == SESSION_TYP and claims.get("sid") and claims.get("exp"):
            self.ended.end(str(claims["sid"]), int(claims["exp"]))

    def cookie_secure(self, request: Request) -> bool:
        if isinstance(self.secure_cookie, bool):
            return self.secure_cookie
        return request.url.scheme == "https"

    def set_cookie(self, response, request: Request, value: str, exp: int) -> None:
        response.set_cookie(
            COOKIE_NAME, value,
            max_age=max(int(exp - self.clock()), 0),
            path="/", httponly=True, samesite="strict",
            secure=self.cookie_secure(request),
        )

    def clear_cookie(self, response, request: Request) -> None:
        response.delete_cookie(
            COOKIE_NAME, path="/", httponly=True, samesite="strict",
            secure=self.cookie_secure(request),
        )


# -- CSRF -----------------------------------------------------------------------


def _origin_of(url: str) -> Optional[str]:
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if not parts.scheme or not parts.netloc:
        return None
    return f"{parts.scheme}://{parts.netloc}".lower()


def check_csrf(request: Request) -> None:
    """Reject a cookie-authenticated unsafe request that did not come from this origin.

    Requires the ``X-RAG-Console: 1`` header (a cross-origin page cannot add it
    without a CORS preflight this server never grants) AND an ``Origin`` — or, when
    the browser omits it, a ``Referer`` — equal to the request's own origin.
    """
    if request.headers.get(CSRF_HEADER) != "1":
        raise _auth_error(403, "csrf_failed", f"Missing {CSRF_HEADER} header.")
    own = f"{request.url.scheme}://{request.url.netloc}".lower()
    origin = request.headers.get("origin")
    source = _origin_of(origin) if origin else None
    if source is None and not origin:
        referer = request.headers.get("referer")
        source = _origin_of(referer) if referer else None
    if source != own:
        raise _auth_error(403, "csrf_failed", "Cross-origin request refused.")


# -- module state + FastAPI guards ------------------------------------------------

_console_auth: Optional[ConsoleAuth] = None


def set_console_auth(auth: Optional[ConsoleAuth]) -> None:
    global _console_auth
    _console_auth = auth


def get_console_auth() -> ConsoleAuth:
    if _console_auth is None:
        raise _auth_error(503, "auth_not_configured", "Console authentication is not initialized.")
    return _console_auth


def _bearer(request: Request) -> Optional[str]:
    header = request.headers.get("authorization") or ""
    if header[:7].lower() == "bearer ":
        return header[7:].strip()
    return None


async def resolve_identity(request: Request, *, enforce_csrf: bool = True) -> ConsoleIdentity:
    """Resolve the caller from a Bearer PAT or the session cookie (in that order)."""
    auth = get_console_auth()
    if not auth.enabled:
        return auth.open_identity()
    token = _bearer(request)
    if token is not None:
        ident = await auth.verify_pat(token)
        await claim_legacy(ident)
        return ident
    value = request.cookies.get(COOKIE_NAME)
    if not value:
        raise _auth_error(401, "login_required", "Sign in to use the console.")
    ident = auth.read_session(value)
    # Sessions are stateless: re-check the token they came from on every request, so
    # revoking it in MCP Gate signs the console out too. (An API key is not an MCP Gate token.)
    reason = None if ident.api_key else check_revoked(ident.jti)
    if reason:
        logger.warning(f"Console session rejected: {reason} (jti {ident.jti_prefix})")
        raise _auth_error(503 if reason == UNAVAILABLE else 401, reason)
    if enforce_csrf and request.method.upper() not in _SAFE_METHODS:
        check_csrf(request)
    await claim_legacy(ident)
    return ident


async def claim_legacy(ident: ConsoleIdentity) -> None:
    """Claim the folders ``ident``'s token still owns under its legacy per-token key.

    The identity comes from a verified token (sign-in / bearer) or from our own signed
    session cookie, which carries the verified token's jti and sub.
    """
    owner = ident.token_owner
    if owner is None:
        return
    from src.adapter.folder_claim import claim_for
    await claim_for(owner)


async def require_console_session(request: Request) -> ConsoleIdentity:
    """FastAPI dependency: any signed-in console user (or a bearer PAT)."""
    return await resolve_identity(request)


async def require_console_admin(request: Request) -> ConsoleIdentity:
    """FastAPI dependency: a console user with admin rights (scope, role claim or API key)."""
    ident = await resolve_identity(request)
    if not ident.is_admin:
        auth = get_console_auth()
        role = (f" or the role {' / '.join(auth.admin_values)} in '{auth.admin_claim}'"
                if auth.admin_claim else "")
        raise _auth_error(403, "admin_required",
                          f"This action needs a token with the '{auth.admin_scope}' scope{role}.")
    return ident


def claim_at(claims: dict, path: str) -> Any:
    """The value at ``path`` in ``claims``: the claim named exactly ``path`` if there is
    one (Auth0-style ``https://example.com/roles``), else a dotted walk
    (``realm_access.roles``, ``resource_access.folio.roles``). None when absent."""
    if path in claims:
        return claims[path]
    value: Any = claims
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


# -- construction -----------------------------------------------------------------


def _derive_key(secret: str | bytes) -> bytes:
    raw = secret.encode() if isinstance(secret, str) else secret
    # Domain-separated, fixed-length HMAC key regardless of the configured secret's length.
    return hmac.new(b"agentic-rag-console-session", raw, hashlib.sha256).digest()


def default_secret_path() -> Path:
    from src.storage.file_storage import FileStorage
    return Path(FileStorage.STORAGE_ROOT) / SECRET_FILE_NAME


def load_or_create_secret(path: Path) -> bytes:
    """Read the persisted session secret, generating it (0600) on first use."""
    try:
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing.encode()
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_urlsafe(48)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(value + "\n")
    logger.info(f"Generated a console session secret at {path}")
    return value.encode()


def build_console_auth(config, verifier=None, secret_path: Optional[Path] = None) -> ConsoleAuth:
    """Build the console auth state from ``config.auth`` (open mode when auth is disabled)."""
    auth_cfg = getattr(config, "auth", None)
    enabled = bool(getattr(auth_cfg, "enabled", False))
    console = getattr(auth_cfg, "console", None)
    session_hours = float(getattr(console, "session_hours", 8) or 8)
    secure_cookie = getattr(console, "secure_cookie", "auto")
    admin_scope = getattr(console, "admin_scope", None) or "rag:admin"
    admin_claim = str(getattr(console, "admin_claim", None) or "").strip()
    admin_values = tuple(str(v) for v in (getattr(console, "admin_values", None) or ()) if str(v))
    if admin_claim and not admin_values:
        raise RuntimeError("auth.console.admin_claim is set but auth.console.admin_values is empty: "
                           "list the role or group values that make a user an admin")
    if not enabled:
        logger.warning(
            "Console authentication is DISABLED (auth.enabled: false): the admin console "
            "at /admin is open to anyone who can reach this port, with full admin rights.")
        return ConsoleAuth(enabled=False, session_hours=session_hours,
                           secure_cookie=secure_cookie, admin_scope=admin_scope)
    configured = (getattr(console, "session_secret", None) or "").strip()
    raw = configured.encode() if configured else load_or_create_secret(
        secret_path or default_secret_path())
    ended = EndedSessions((secret_path or default_secret_path()).with_name(ENDED_FILE_NAME))
    return ConsoleAuth(enabled=True, verifier=verifier, secret=_derive_key(raw),
                       session_hours=session_hours, secure_cookie=secure_cookie,
                       admin_scope=admin_scope, admin_claim=admin_claim,
                       admin_values=admin_values, ended=ended)
