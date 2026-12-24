"""Named admin API keys from the environment (``FOLIO_API_KEYS``).

For running Folio without an OAuth server, or next to one (a script key while people
sign in through OIDC). The variable holds comma-separated ``<name>:<key>`` pairs::

    FOLIO_API_KEYS="ops:3f9c...,ci-backup:b71e..."

- A name is 1-64 characters of ``A-Z a-z 0-9 _ -``; it names the owner of the folders
  the key creates (``key:<name>``) and appears in logs and the console. The key itself
  is never logged, returned or shown.
- A key is at least 32 characters, without spaces or commas
  (``python -c "import secrets; print(secrets.token_urlsafe(32))"``).
- Every key is an admin: it carries the admin scope and every required scope.

The keys come from the environment only, never from a config file, so they stay out of
``config/`` and backups of it. A malformed value refuses startup; the message names the
entry by position or name, never the key.

A presented token is compared with every key in constant time (SHA-256 digests compared
with ``hmac.compare_digest``, all keys every time), so the time taken says nothing about
which key, or how much of one, matched.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass
from typing import Optional

ENV_VAR = "FOLIO_API_KEYS"
OWNER_PREFIX = "key:"
MIN_KEY_CHARS = 32
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


@dataclass(frozen=True)
class ApiKeys:
    """The configured keys, held as SHA-256 digests (the plain keys are not kept)."""

    _entries: tuple[tuple[str, bytes], ...]

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self._entries]

    def __len__(self) -> int:
        return len(self._entries)

    def match(self, token: Optional[str]) -> Optional[str]:
        """The name of the key equal to ``token``, or None. Constant time over all keys."""
        if not token:
            return None
        presented = _digest(token)
        found = None
        for name, digest in self._entries:
            if hmac.compare_digest(presented, digest) and found is None:
                found = name
        return found

    def fingerprint(self, name: str) -> Optional[str]:
        """A short fingerprint of the key called ``name`` (None when there is none).

        Stored in a console session so that replacing or removing the key ends the
        sessions signed in with it. It is a digest prefix of a high-entropy key.
        """
        for n, digest in self._entries:
            if n == name:
                return hashlib.sha256(b"folio-api-key-session:" + digest).hexdigest()[:32]
        return None


def parse_api_keys(raw: Optional[str]) -> Optional[ApiKeys]:
    """Parse ``FOLIO_API_KEYS``; None when it is empty. RuntimeError on a bad entry."""
    raw = (raw or "").strip()
    if not raw:
        return None
    entries: list[tuple[str, bytes]] = []
    names: set[str] = set()
    digests: set[bytes] = set()
    for pos, item in enumerate(raw.split(","), start=1):
        item = item.strip()
        name, sep, key = item.partition(":")
        name, key = name.strip(), key.strip()
        where = f"{ENV_VAR} entry {pos}"
        if not sep or not name or not key:
            raise RuntimeError(f"{where} is not <name>:<key>")
        if not _NAME_RE.match(name):
            raise RuntimeError(
                f"{where}: the name must be 1-64 characters of A-Z a-z 0-9 _ - "
                "(starting with a letter or digit)")
        if len(key) < MIN_KEY_CHARS or any(c.isspace() for c in key):
            raise RuntimeError(
                f"{where} ({name}): the key must be at least {MIN_KEY_CHARS} characters "
                "without spaces")
        if name in names:
            raise RuntimeError(f"{where}: the name {name!r} is used twice")
        digest = _digest(key)
        if digest in digests:
            raise RuntimeError(f"{where} ({name}): the same key is given to two names")
        names.add(name)
        digests.add(digest)
        entries.append((name, digest))
    return ApiKeys(tuple(entries))


def load_api_keys() -> Optional[ApiKeys]:
    """The keys in the process environment (None when ``FOLIO_API_KEYS`` is unset or empty)."""
    return parse_api_keys(os.environ.get(ENV_VAR))


def owner_key_for_name(name: str) -> str:
    """The folder owner key of a key name: ``key:<name>``."""
    return OWNER_PREFIX + name


# -- module state ---------------------------------------------------------------------

_api_keys: Optional[ApiKeys] = None


def set_api_keys(keys: Optional[ApiKeys]) -> None:
    global _api_keys
    _api_keys = keys


def get_api_keys() -> Optional[ApiKeys]:
    return _api_keys


def match_api_key(token: Optional[str]) -> Optional[str]:
    """The name of the configured key equal to ``token``, or None (also when none are set)."""
    keys = _api_keys
    return keys.match(token) if keys is not None else None
