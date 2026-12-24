"""Resource-server side of OAuth 2.1: verify access tokens and API keys.

Folio never issues tokens. It trusts one authorization server (MCP Gate, or any OIDC
provider such as Keycloak, Entra ID or Auth0), finds its signing keys through OIDC
discovery (``{issuer}/.well-known/openid-configuration`` -> ``jwks_uri``, falling back to
``{issuer}/.well-known/jwks.json``) and verifies every bearer token OFFLINE (RS256 and
ES256 by default; ``none`` and HS* are never accepted). Named admin API keys
(``FOLIO_API_KEYS``, src/auth/api_keys.py) work next to it, or alone. Two consumers use
this module:

- The REST API + MCP tool filter go through ``FolioTokenVerifier`` (API keys, then the
  PyJWT-based ``McpGateTokenVerifier``), registered via ``set_token_verifier``; they only
  rely on the ``TokenVerifyResult`` shape and the ``async verify(token)`` contract.
- The FastMCP ``/mcp`` transport uses ``build_auth_provider`` (FastMCP's
  ``RemoteAuthProvider`` + ``JWTVerifier``), which also publishes
  ``/.well-known/oauth-protected-resource/mcp`` so OAuth-capable MCP clients can
  discover where to sign in. With API keys only there is no authorization server to
  name, so nothing is published.

Both also consult MCP Gate's revocation feed (``src/auth/revocation.py``) when
``auth.revocation`` is enabled, so a token revoked in MCP Gate stops working here
within a poll interval instead of at its expiry.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional

import jwt

from src.auth.api_keys import ApiKeys, load_api_keys, owner_key_for_name
from src.auth.jwks import JwksResolver
from src.auth.revocation import REVOKED, check_revoked
from src.log import get_auth_logger

logger = get_auth_logger()


@dataclass
class TokenVerifyResult:
    """Token verification result."""
    valid: bool
    user_name: Optional[str] = None
    scopes: Optional[list] = None
    expires_at: Optional[int] = None
    error: Optional[str] = None
    # JWT ID of the verified token (per-token owner key); None for opaque tokens.
    jti: Optional[str] = None
    # Machine-readable failure reason (e.g. "token_expired", "wrong_audience"),
    # set by the offline verifier so callers can explain a rejection.
    error_code: Optional[str] = None
    # The verified token's claims (None for an API key): the console reads the admin
    # role claim from them.
    claims: Optional[dict] = None
    # The name of the API key the token is (None for a JWT). Such a caller is an admin and
    # owns its folders as ``key:<name>``.
    api_key: Optional[str] = None


# Where the FastMCP app serves MCP (app.py mounts it at the root; its transport path is /mcp)
MCP_PATH = "/mcp"

# Signature algorithms a token may use: asymmetric only. ``none`` and the HS* family (a
# shared secret, which a resource server must never hold) are refused at startup.
ASYMMETRIC_ALGORITHMS = frozenset({
    "RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512"})
DEFAULT_ALGORITHMS = ("RS256", "ES256")


@dataclass(frozen=True)
class AuthSettings:
    """Resolved authentication settings (issuer, audience and public base URL)."""
    issuer: str
    base_url: str
    audience: str
    required_scopes: list[str] = field(default_factory=list)
    # auth.internal_url: where this server reaches MCP Gate, when not at the issuer URL
    internal_url: Optional[str] = None
    # auth.algorithms: token signature algorithms accepted (asymmetric only)
    algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS

    @property
    def fetch_base(self) -> str:
        """The MCP Gate base URL this server sends its own requests to (JWKS, revocation feed,
        discovery documents): ``auth.internal_url`` when set, else the issuer. Tokens are
        still checked against ``issuer``."""
        return self.internal_url or self.issuer

    @property
    def accepted_issuers(self) -> list[str]:
        """``iss`` values accepted: the issuer with and without a trailing slash (``issuer`` is
        stored without one; Auth0, for one, writes it with one)."""
        return [self.issuer, self.issuer + "/"]

    @property
    def discovery_url(self) -> str:
        """The issuer's OIDC discovery document, fetched from ``fetch_base``."""
        return f"{self.fetch_base}/.well-known/openid-configuration"

    @property
    def jwks_uri(self) -> str:
        """The fallback JWKS endpoint (MCP Gate's), used when the issuer has no OIDC
        discovery document; fetched from ``fetch_base``."""
        return f"{self.fetch_base}/.well-known/jwks.json"


def _algorithms_from_config(auth) -> tuple[str, ...]:
    raw = getattr(auth, "algorithms", None) or DEFAULT_ALGORITHMS
    algs = tuple(str(a).strip() for a in raw if str(a).strip())
    bad = [a for a in algs if a not in ASYMMETRIC_ALGORITHMS]
    if bad or not algs:
        raise RuntimeError(
            f"auth.algorithms: {bad or 'empty'} not accepted; use asymmetric algorithms only "
            f"({', '.join(sorted(ASYMMETRIC_ALGORITHMS))})")
    return algs


def settings_from_config(config) -> Optional[AuthSettings]:
    """Return the effective OIDC settings for ``config.auth``, or None when there is no
    issuer to trust: auth disabled, or API keys only (``auth.issuer`` empty and
    ``FOLIO_API_KEYS`` set).

    Mirrors Morphyard's ``resolve_auth_settings``: audience defaults to the server's own
    MCP URL (``http://<host>:<port>/mcp``) when left empty in config.
    """
    auth = getattr(config, "auth", None)
    if auth is None or not getattr(auth, "enabled", False):
        return None

    issuer = str(getattr(auth, "issuer", None) or "").strip()
    if not issuer:
        if load_api_keys() is not None:
            return None  # API keys only
        raise RuntimeError(
            "auth.enabled is true but there is nothing to check callers against: set "
            "auth.issuer to the MCP Gate or OIDC issuer URL, or set FOLIO_API_KEYS "
            "(docs/auth.md)"
        )

    server = getattr(config, "server", None)
    host = getattr(server, "host", "127.0.0.1")
    if host == "0.0.0.0":
        host = "127.0.0.1"  # 0.0.0.0 is a bind address, not a reachable audience URL
    port = getattr(server, "port", 8000)
    base_url = f"http://{host}:{port}".rstrip("/")

    audience = getattr(auth, "audience", None) or f"{base_url}/mcp"
    # The audience is this server's public MCP URL. Advertise that address, not the bind
    # address: in a container or behind a reverse proxy, http://127.0.0.1:<port> in the 401
    # challenge (resource_metadata) and the RFC 9728 document sends OAuth clients nowhere.
    if str(audience).rstrip("/").endswith(MCP_PATH):
        base_url = str(audience).rstrip("/")[: -len(MCP_PATH)]
    required_scopes = list(getattr(auth, "required_scopes", None) or [])
    internal_url = str(getattr(auth, "internal_url", None) or "").strip().rstrip("/") or None

    return AuthSettings(
        issuer=str(issuer).rstrip("/"),
        base_url=base_url,
        audience=audience,
        required_scopes=required_scopes,
        internal_url=internal_url,
        algorithms=_algorithms_from_config(auth),
    )


def _parse_scopes(claims: dict) -> list[str]:
    """Normalise scopes from a JWT: RFC 8693 space-delimited ``scope`` or list ``scopes``."""
    raw = claims.get("scope")
    if isinstance(raw, str):
        return raw.split()
    scopes = claims.get("scopes")
    if isinstance(scopes, (list, tuple)):
        return list(scopes)
    if isinstance(scopes, str):
        return scopes.split()
    return []


def _error_code(exc: Exception) -> str:
    """Map a PyJWT exception to a stable, machine-readable rejection reason.

    Order matters: several of these are subclasses of one another
    (InvalidSignatureError < DecodeError, PyJWKClientConnectionError < PyJWKClientError).
    """
    if isinstance(exc, jwt.ExpiredSignatureError):
        return "token_expired"
    if isinstance(exc, jwt.InvalidAudienceError):
        return "wrong_audience"
    if isinstance(exc, jwt.InvalidIssuerError):
        return "wrong_issuer"
    if isinstance(exc, jwt.InvalidSignatureError):
        return "bad_signature"
    if isinstance(exc, jwt.PyJWKClientConnectionError):
        return "jwks_unavailable"
    if isinstance(exc, jwt.PyJWKClientError):
        return "unknown_signing_key"
    if isinstance(exc, jwt.MissingRequiredClaimError):
        return "missing_claim"
    if isinstance(exc, jwt.DecodeError):
        return "malformed_token"
    return "invalid_token"


class McpGateTokenVerifier:
    """Offline JWT verifier for access tokens of the trusted issuer (MCP Gate or OIDC).

    Its contract is ``async verify(token) -> TokenVerifyResult``; the REST
    dependencies and the MCP tool filter rely on nothing else.

    Verification is done with PyJWT + ``jwt.PyJWKClient`` (the robust, well-documented
    path — no dependency on FastMCP internals). The PyJWKClient is created once and
    caches signing keys; the synchronous PyJWT calls run in a worker thread so
    ``verify`` stays non-blocking.
    """

    def __init__(self, settings: AuthSettings):
        self._settings = settings
        self._resolver = JwksResolver(settings)
        # Created on first use, once the JWKS URL is known (OIDC discovery). PyJWKClient
        # caches fetched keys internally; keep one instance alive.
        self._jwk_client: Optional[jwt.PyJWKClient] = None
        logger.info(
            f"Token verifier initialized: issuer={settings.issuer} "
            f"audience={settings.audience} algorithms={','.join(settings.algorithms)}"
        )

    def _client(self):
        if self._jwk_client is None:
            self._jwk_client = jwt.PyJWKClient(self._resolver.resolve())
        return self._jwk_client

    def _verify_sync(self, token: str) -> TokenVerifyResult:
        """Blocking verification (runs in a thread)."""
        try:
            signing_key = self._client().get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=list(self._settings.algorithms),
                audience=self._settings.audience,
                issuer=self._settings.accepted_issuers,
                options={"require": ["exp"]},
            )
        except jwt.PyJWTError as e:
            return TokenVerifyResult(valid=False, error=str(e), error_code=_error_code(e))
        except Exception as e:  # noqa: BLE001 - JWKS fetch / network failures
            logger.warning(f"Token verification error: {e}")
            return TokenVerifyResult(valid=False, error=str(e), error_code="invalid_token")

        scopes = _parse_scopes(claims)

        # Enforce required scopes, if configured.
        if self._settings.required_scopes:
            missing = [s for s in self._settings.required_scopes if s not in scopes]
            if missing:
                return TokenVerifyResult(
                    valid=False,
                    error=f"insufficient_scope: missing {missing}",
                    error_code="insufficient_scope",
                )

        jti = claims.get("jti")
        return TokenVerifyResult(
            valid=True,
            user_name=claims.get("sub"),
            scopes=scopes,
            expires_at=claims.get("exp"),
            jti=str(jti) if jti else None,
            claims=claims,
        )

    async def verify(self, token: str) -> TokenVerifyResult:
        """Verify a bearer token offline. Non-blocking (PyJWT runs in a thread).

        A token that verifies but is on MCP Gate's revocation list (or arrives while
        the list is stale under ``fail_mode: closed``) is rejected.
        """
        result = await asyncio.to_thread(self._verify_sync, token)
        if not result.valid:
            return result
        reason = check_revoked(result.jti)
        if reason:
            logger.warning(f"Bearer token rejected: {reason} (jti {(result.jti or '-')[:8]}...)")
            message = ("token has been revoked" if reason == REVOKED
                       else "revocation status unavailable")
            return TokenVerifyResult(valid=False, error=message, error_code=reason)
        return result


class FolioTokenVerifier:
    """REST / console / tool-list verifier: an API key, else a JWT of the trusted issuer.

    ``jwt_verifier`` is None with API keys only; ``api_keys`` is None without them. An
    API key result carries the admin scope and every required scope, no claims and no
    expiry; it never goes through the revocation list (keys are not MCP Gate tokens).
    """

    def __init__(self, *, jwt_verifier: Optional[McpGateTokenVerifier],
                 api_keys: Optional[ApiKeys], admin_scope: str = "rag:admin",
                 required_scopes: Optional[list[str]] = None):
        self.jwt_verifier = jwt_verifier
        self.api_keys = api_keys
        self._key_scopes = sorted({admin_scope, *(required_scopes or [])})

    async def verify(self, token: str) -> TokenVerifyResult:
        name = self.api_keys.match(token) if self.api_keys is not None else None
        if name is not None:
            return TokenVerifyResult(valid=True, user_name=owner_key_for_name(name),
                                     scopes=list(self._key_scopes), api_key=name)
        # Without an issuer, or with keys and a value that is no JWT (three dot-separated
        # parts), the caller meant a key: say so rather than "malformed token".
        if self.jwt_verifier is None or (self.api_keys is not None and token.count(".") != 2):
            return TokenVerifyResult(valid=False, error="not a valid API key",
                                     error_code="invalid_api_key")
        return await self.jwt_verifier.verify(token)


def build_auth_provider(config):
    """Return the FastMCP auth provider for ``config.auth``, or None when disabled.

    With an issuer: a ``RemoteAuthProvider`` around ``FolioMcpVerifier`` (API keys, then
    FastMCP's ``JWTVerifier`` per accepted algorithm, against the discovered JWKS). It
    governs the FastMCP ``/mcp`` transport and publishes the RFC 9728 protected-resource
    metadata naming the issuer. With API keys only: the verifier alone (no metadata, as
    there is no authorization server to send clients to).
    """
    auth = getattr(config, "auth", None)
    if auth is None or not getattr(auth, "enabled", False):
        logger.warning("Authentication is DISABLED - every client can call the tools")
        return None
    settings = settings_from_config(config)
    api_keys = load_api_keys()

    # Imported lazily so a disabled-auth deployment need not import FastMCP auth stack.
    from fastmcp.server.auth import RemoteAuthProvider

    from src.auth.fastmcp_verifier import FolioMcpVerifier

    console = getattr(auth, "console", None)
    verifier = FolioMcpVerifier(
        settings=settings,
        api_keys=api_keys,
        admin_scope=getattr(console, "admin_scope", None) or "rag:admin",
        required_scopes=list(getattr(auth, "required_scopes", None) or []),
    )
    keys_note = f" api_keys={','.join(api_keys.names)}" if api_keys else ""
    if settings is None:
        logger.info(f"Authentication enabled: API keys only{keys_note}")
        return verifier
    provider = RemoteAuthProvider(
        token_verifier=verifier,
        # A plain string is published as-is; AnyHttpUrl would add a trailing slash that mcp 2 clients
        # reject as an issuer mismatch (RFC 8414 3.3 compares issuers as exact strings).
        authorization_servers=[settings.issuer],
        base_url=settings.base_url,
    )
    logger.info(
        f"Authentication enabled: issuer={settings.issuer} audience={settings.audience}{keys_note}"
    )
    return provider
