"""Planning a sync run (#21, #22): src/domain/sources/plan.py.

Requirement (decided 2026-12-24): new items are added, items whose change token moved
are read again, unchanged ones are left; a file is removed only after a complete
listing and once missing for the kind's number of runs; a run removing more than half
of the source's files stops until confirmed, and the confirmation covers the number it
reported; a sync never touches a file it did not create (a taken name or a mapping to
someone else's file is a conflict).
"""

from __future__ import annotations

from src.domain.sources.base import ListedItem, Listing
from src.domain.sources.plan import NAME_TAKEN, NOT_OURS, StoredItem, plan_sync

SID = 7


def _item(key, version="v1", error=None):
    return ListedItem(key=key, name=key, version=version, size=1, error=error)


def _stored(key, version="v1", file_id=None, source=SID, misses=0):
    return StoredItem(key=key, file_id=file_id or f"f-{key}", version=version,
                      miss_count=misses, file_source_id=source)


def _plan(items, stored=(), names=None, complete=True, prune=1, confirmed=0):
    st = {s.key: s for s in stored}
    taken = names if names is not None else {s.key: s.file_source_id for s in stored if s.file_id}
    return plan_sync(Listing(items=list(items), complete=complete), st, taken,
                     source_id=SID, prune_after_misses=prune, confirmed_removal=confirmed)


def test_new_changed_unchanged_missing():
    """SRC-30"""
    p = _plan([_item("new.md"), _item("same.md"), _item("moved.md", "v2")],
              [_stored("same.md"), _stored("moved.md"), _stored("gone.md"), _stored("keep.md")],
              confirmed=0)
    assert [i.key for i in p.add] == ["new.md"]
    assert [i.key for i in p.unchanged] == ["same.md"]
    assert [(i.key, f) for i, f in p.check] == [("moved.md", "f-moved.md")]
    assert sorted(p.remove) == [("gone.md", "f-gone.md"), ("keep.md", "f-keep.md")]
    assert p.stop_removal is None  # 2 of 4 is not more than half


def test_rename_is_a_removal_and_an_addition():
    """SRC-31"""
    p = _plan([_item("b.md"), _item("x.md")], [_stored("a.md"), _stored("x.md"), _stored("y.md"),
                                               _stored("z.md")])
    assert [i.key for i in p.add] == ["b.md"] and ("a.md", "f-a.md") in p.remove


def test_incomplete_listing_removes_nothing():
    """SRC-32"""
    p = _plan([_item("a.md")], [_stored("a.md"), _stored("b.md")], complete=False)
    assert p.remove == [] and p.missed == {} and p.forget == [] and p.stop_removal is None


def test_name_taken_by_an_upload_is_a_conflict():
    """SRC-33 -- the upload (source None) is never planned for change or removal."""
    p = _plan([_item("report.pdf")], [], names={"report.pdf": None})
    assert p.add == [] and p.conflicts == [(_item("report.pdf"), NAME_TAKEN)]


def test_name_taken_by_another_source_is_a_conflict():
    """SRC-34"""
    p = _plan([_item("a.md")], [], names={"a.md": SID + 1})
    assert p.conflicts == [(_item("a.md"), NAME_TAKEN)]


def test_a_mapping_to_a_file_that_is_not_ours_is_never_touched():
    """SRC-35 -- even when listed as changed, or when missing."""
    upload = _stored("a.md", file_id="upload-1", source=None)
    other = _stored("b.md", file_id="other-1", source=SID + 1)
    p = _plan([_item("a.md", "v2")], [upload, other, _stored("c.md")])
    assert p.check == [] and p.add == []
    assert p.conflicts == [(_item("a.md", "v2"), NOT_OURS)]
    assert all(fid not in ("upload-1", "other-1") for _, fid in p.remove)
    assert "b.md" in p.forget  # its row is dropped, the file stays


def test_an_item_whose_file_was_deleted_is_added_again():
    """SRC-36"""
    p = _plan([_item("a.md")], [StoredItem(key="a.md", file_id=None, version="v1")], names={})
    assert [i.key for i in p.add] == ["a.md"]


def test_listed_with_an_error_is_failed_and_kept():
    """SRC-37 -- grown past the size limit: not read, not removed."""
    p = _plan([_item("big.pdf", "v2", error="File size exceeds limit")], [_stored("big.pdf")])
    assert [i.key for i in p.failed] == ["big.pdf"] and p.check == [] and p.remove == []


def test_more_than_half_stops_the_run():
    """SRC-38"""
    p = _plan([_item("a.md")], [_stored(k) for k in ("a.md", "b.md", "c.md")])
    assert p.stop_removal == 2 and p.tracked_files == 3


def test_confirmation_covers_the_reported_count_only():
    """SRC-39"""
    stored = [_stored(k) for k in ("a.md", "b.md", "c.md", "d.md")]
    assert _plan([_item("a.md")], stored, confirmed=3).stop_removal is None
    assert _plan([], stored, confirmed=3).stop_removal == 4


def test_removing_every_file_of_a_one_file_source_stops():
    """SRC-40 -- 1 of 1 is more than half."""
    assert _plan([], [_stored("a.md")]).stop_removal == 1


def test_misses_below_the_threshold_are_counted_not_removed():
    """SRC-41 -- a kind that removes after two complete misses (crawls, later)."""
    stored = [_stored(k) for k in ("a.md", "b.md", "c.md")] + [_stored("d.md", misses=1)]
    p = _plan([_item("a.md"), _item("b.md")], stored, prune=2)
    assert p.missed == {"c.md": 1} and p.remove == [("d.md", "f-d.md")]
