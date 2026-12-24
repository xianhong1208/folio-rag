"""What one sync run does with a listing (no I/O here).

Rules (#21 / #22, decided 2026-12-24):

- A sync never deletes or rewrites a file it did not create. A new item whose name is
  already taken in the folder (an upload, or another source's file) is a *conflict*:
  the file is left alone and the item is reported. An item mapped to a file that is not
  this source's file (``Files.source_id``) is a conflict too.
- Files are removed only after a *complete* listing, once an item has been missing for
  ``prune_after_misses`` complete listings in a row (directories: 1).
- A run that would remove more than half of the source's files stops before changing
  anything and waits for confirmation. A confirmation covers the number of removals the
  stopped run reported; a run that would remove more stops again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.domain.sources.base import ListedItem, Listing

NAME_TAKEN = "a file with this name is already in the folder and was not created by this source"
NOT_OURS = "the file it maps to was not created by this source; left alone"


@dataclass(frozen=True)
class StoredItem:
    """A SourceItems row, with the source of the file it maps to (None: no file)."""
    key: str
    file_id: Optional[str]
    version: Optional[str]
    miss_count: int = 0
    file_source_id: Optional[int] = None


@dataclass
class SyncPlan:
    add: List[ListedItem] = field(default_factory=list)
    # (item, file_id): the token changed; fetched, and replaced when the hash differs
    check: List[Tuple[ListedItem, str]] = field(default_factory=list)
    unchanged: List[ListedItem] = field(default_factory=list)
    failed: List[ListedItem] = field(default_factory=list)  # listed with an error
    conflicts: List[Tuple[ListedItem, str]] = field(default_factory=list)
    # (key, file_id): missing long enough, file is this source's
    remove: List[Tuple[str, str]] = field(default_factory=list)
    # keys of rows to forget without touching a file (no file, or not ours)
    forget: List[str] = field(default_factory=list)
    # key -> new miss count, for items missing fewer times than the threshold
    missed: Dict[str, int] = field(default_factory=dict)
    # Set when the run stops for confirmation: how many files it would remove
    stop_removal: Optional[int] = None
    tracked_files: int = 0


def plan_sync(listing: Listing, stored: Dict[str, StoredItem], taken_names: Dict[str, Optional[int]],
              *, source_id: int, prune_after_misses: int, confirmed_removal: int = 0) -> SyncPlan:
    """Plan a run.

    ``stored``: this source's SourceItems rows by key. ``taken_names``: every file name in
    the folder -> the source that created that file (None for an upload).
    ``confirmed_removal``: removals the person confirmed after a stopped run (0: none).
    """
    plan = SyncPlan()
    plan.tracked_files = sum(1 for s in stored.values()
                             if s.file_id and s.file_source_id == source_id)
    listed = set()
    for item in listing.items:
        listed.add(item.key)
        row = stored.get(item.key)
        has_file = row is not None and row.file_id is not None
        if has_file and row.file_source_id != source_id:
            plan.conflicts.append((item, NOT_OURS))
            continue
        if item.error:
            plan.failed.append(item)
            continue
        if not has_file:
            if item.name in taken_names:
                plan.conflicts.append((item, NAME_TAKEN))
            else:
                plan.add.append(item)
            continue
        if row.version == item.version:
            plan.unchanged.append(item)
        else:
            plan.check.append((item, row.file_id))

    if not listing.complete:
        return plan
    for key, row in stored.items():
        if key in listed:
            continue
        misses = row.miss_count + 1
        has_own_file = row.file_id is not None and row.file_source_id == source_id
        if not has_own_file:
            plan.forget.append(key)
        elif misses >= prune_after_misses:
            plan.remove.append((key, row.file_id))
        else:
            plan.missed[key] = misses

    n = len(plan.remove)
    if n and n * 2 > plan.tracked_files and n > confirmed_removal:
        plan.stop_removal = n
    return plan
