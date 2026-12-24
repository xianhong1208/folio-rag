"""The ``/mcp`` token verifier: API keys, then FastMCP's ``JWTVerifier`` plus MCP Gate's
revocation feed.

Imported lazily by ``build_auth_provider`` so a disabled-auth deployment never imports the
FastMCP auth stack.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import jwt
from fastmcp.server.auth import AccessToken, TokenVerifier
from fastmcp.server.auth.providers.jwt import JWTVerifier

from src.auth.api_keys import ApiKeys, owner_key_for_name
from src.auth.jwks import JwksResolver
from src.auth.revocation import check_revoked
from src.log import get_auth_logger

logger = get_auth_logger()


class RevocationAwareJWTVerifier(JWTVerifier):
    """Offline verification (one algorithm) plus a lookup in the revocation list.

    Returning None makes FastMCP answer 401 ``invalid_token``, the same as for an
    expired or badly signed token.
    """

    async def load_access_token(self, token: str) -> AccessToken | None:
        result = await super().load_access_token(token)
        if result is None:
            return None
        jti = (result.claims or {}).get("jti")
        reason = check_revoked(str(jti) if jti else None)
        if reason:
            logger.warning(f"MCP bearer token rejected: {reason} (client {result.client_id}, "
                           f"jti {str(jti)[:8]}...)")
            return None
        return result


class FolioMcpVerifier(TokenVerifier):
    """Verify a ``/mcp`` bearer token: a configured API key, else a JWT of the issuer.

    FastMCP's ``JWTVerifier`` accepts one algorithm per instance, so one is built per
    accepted algorithm (``auth.algorithms``), on first use, once the JWKS URL is known
    (OIDC discovery, src/auth/mcp_gate_auth.py ``JwksResolver``). A token whose header
    names another algorithm (``none``, HS256, ...) is refused before any key is looked up.
    """

    def __init__(self, *, settings, api_keys: Optional[ApiKeys], admin_scope: str,
                 required_scopes: list[str]):
        super().__init__(required_scopes=required_scopes)
        self._settings = settings
        self._api_keys = api_keys
        self._key_scopes = sorted({admin_scope, *required_scopes})
        self._by_alg: dict[str, RevocationAwareJWTVerifier] = {}
        self._resolver = None
        if settings is not None:
            self._resolver = JwksResolver(settings)

    async def verify_token(self, token: str) -> AccessToken | None:
        return await self.load_access_token(token)

    async def load_access_token(self, token: str) -> AccessToken | None:
        name = self._api_keys.match(token) if self._api_keys is not None else None
        if name is not None:
            return AccessToken(token=token, client_id=owner_key_for_name(name),
                               scopes=list(self._key_scopes), expires_at=None, claims={})
        if self._settings is None:
            return None
        try:
            alg = jwt.get_unverified_header(token).get("alg")
        except jwt.PyJWTError:
            return None
        if alg not in self._settings.algorithms:
            logger.warning(f"MCP bearer token rejected: algorithm {alg!r} is not accepted")
            return None
        verifier = await self._verifier_for(alg)
        if verifier is None:
            return None
        return await verifier.load_access_token(token)

    async def _verifier_for(self, alg: str) -> Optional[RevocationAwareJWTVerifier]:
        verifier = self._by_alg.get(alg)
        if verifier is not None:
            return verifier
        try:
            jwks_uri = await asyncio.to_thread(self._resolver.resolve)
        except jwt.PyJWKClientConnectionError as e:
            logger.warning(f"MCP bearer token not checked: {e}")
            return None
        s = self._settings
        verifier = RevocationAwareJWTVerifier(
            jwks_uri=jwks_uri, issuer=s.accepted_issuers, audience=s.audience, algorithm=alg,
            required_scopes=s.required_scopes)
        return self._by_alg.setdefault(alg, verifier)
