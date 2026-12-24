"""What a source kind provides to the sync engine.

A source lists its items and opens one item for reading. Each listed item has a key
that stays the same while the item exists (a relative path, later a URL or an object
key), the file name it gets in the folder, and a change token (``version``): when the
token is the same as last run, the item is not read again. When it differs, the item is
read and its sha256 decides whether the content really changed.

``Listing.complete`` is False when the source could not see everything it holds (a
directory it could not read): then nothing is removed from the folder that run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import BinaryIO, List, Optional, Protocol


class SourceConfigError(ValueError):
    """A source's settings are not allowed (422 when adding it; the run fails later on)."""


class SourceItemError(ValueError):
    """One item cannot be read (the run goes on with the others)."""


@dataclass(frozen=True)
class ListedItem:
    key: str
    name: str
    version: str
    size: Optional[int] = None
    # Listed, but cannot be added as it is (too large, name too long): never removed
    # for it, never fetched.
    error: Optional[str] = None


@dataclass
class Listing:
    items: List[ListedItem] = field(default_factory=list)
    complete: bool = True
    # Entries skipped or not readable, for the run summary (at most a few are kept).
    problems: List[str] = field(default_factory=list)


class Source(Protocol):
    kind: str
    # Complete listings in a row an item must be missing from before its file is removed.
    prune_after_misses: int

    def list_items(self) -> Listing: ...

    def open_item(self, item: ListedItem) -> BinaryIO: ...
