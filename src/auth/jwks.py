"""Find the trusted issuer's JWKS URL: OIDC discovery, else MCP Gate's fixed path.

Shared by the REST verifier (src/auth/mcp_gate_auth.py) and the ``/mcp`` verifier
(src/auth/fastmcp_verifier.py).
"""

from __future__ import annotations

import threading
from typing import Optional

import httpx
import jwt

from src.log import get_auth_logger

logger = get_auth_logger()


class JwksResolver:
    """Find the issuer's JWKS URL once: OIDC discovery, else MCP Gate's fixed path.

    - The discovery document answers with a ``jwks_uri``: use it. When ``auth.internal_url``
      is set and the URI starts with the public issuer URL, that prefix is swapped for the
      internal one (the keys are fetched where this server reaches the issuer).
    - It answers 404 (or another 4xx, or no usable ``jwks_uri``): fall back to
      ``{fetch_base}/.well-known/jwks.json`` for good.
    - It cannot be reached, or answers 5xx: raise ``PyJWKClientConnectionError`` and ask
      again on the next token, so an issuer that starts after Folio is picked up.
    """

    def __init__(self, settings, timeout: float = 5.0):
        self._settings = settings
        self._timeout = timeout
        self._uri: Optional[str] = None
        self._lock = threading.Lock()

    def resolve(self) -> str:
        if self._uri is not None:
            return self._uri
        with self._lock:
            if self._uri is None:
                self._uri = self._discover()
            return self._uri

    def _discover(self) -> str:
        s = self._settings
        url = s.discovery_url
        try:
            resp = httpx.get(url, timeout=self._timeout)
        except httpx.HTTPError as e:
            raise jwt.PyJWKClientConnectionError(f"cannot read {url}: {e}") from e
        if resp.status_code >= 500:
            raise jwt.PyJWKClientConnectionError(f"{url} answered HTTP {resp.status_code}")
        uri = None
        if resp.status_code == 200:
            try:
                doc = resp.json()
            except ValueError:
                doc = None
            candidate = doc.get("jwks_uri") if isinstance(doc, dict) else None
            if isinstance(candidate, str) and candidate.startswith(("https://", "http://")):
                uri = candidate
                if s.internal_url and uri.startswith(s.issuer + "/"):
                    uri = s.internal_url + uri[len(s.issuer):]
        if uri is None:
            logger.info(f"No OIDC discovery at {url} (HTTP {resp.status_code}); "
                        f"using {s.jwks_uri}")
            return s.jwks_uri
        logger.info(f"Signing keys from OIDC discovery: jwks_uri={uri}")
        return uri
