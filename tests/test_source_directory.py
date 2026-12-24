"""Server-directory sources (#21): which paths may be read, and what a listing holds.

Requirement: a directory source reads only at or below a root listed in
``rag.sources.directory_roots`` (none listed = the feature is off); no ``..``; symlinks
are followed only when they resolve inside the root; only regular files are listed and
read (no FIFOs or devices); hidden entries and file types uploads refuse are skipped;
files over the upload size limit are listed with an error, never read; a directory that
cannot be read makes the listing incomplete. Runs on real files under tmp_path.
"""

from __future__ import annotations

import os

import pytest

from src.domain.sources.base import ListedItem, SourceConfigError, SourceItemError
from src.domain.sources.directory import DirectorySource, check_path, validate_config


@pytest.fixture()
def tree(tmp_path):
    root = tmp_path / "root"
    docs = root / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "a.md").write_text("alpha")
    (docs / "sub" / "b.txt").write_text("beta")
    (docs / ".hidden.md").write_text("no")
    (docs / ".git").mkdir()
    (docs / ".git" / "c.md").write_text("no")
    (docs / "tool.exe").write_bytes(b"MZ")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("secret")
    return root, docs, outside


def _keys(listing):
    return [i.key for i in listing.items]


class TestPaths:
    def test_no_roots_means_off(self, tree):
        """SRC-01"""
        _, docs, _ = tree
        with pytest.raises(SourceConfigError, match="off"):
            check_path(str(docs), [])

    @pytest.mark.parametrize("bad", ["docs", "", "  "])
    def test_relative_or_empty_is_refused(self, tree, bad, monkeypatch):
        """SRC-02 -- even when the working directory makes a relative path land inside a root."""
        root, _, _ = tree
        monkeypatch.chdir(root)
        with pytest.raises(SourceConfigError):
            check_path(bad, [str(root)])

    def test_dotdot_is_refused_even_when_it_lands_inside(self, tree):
        """SRC-03"""
        root, docs, _ = tree
        with pytest.raises(SourceConfigError, match=r"\.\."):
            check_path(f"{docs}/sub/../sub", [str(root)])

    def test_outside_every_root_is_refused(self, tree):
        """SRC-04"""
        root, _, outside = tree
        with pytest.raises(SourceConfigError, match="not inside"):
            check_path(str(outside), [str(root)])

    def test_a_sibling_with_the_root_as_prefix_is_outside(self, tmp_path):
        """SRC-05 -- /x/root2 is not inside /x/root."""
        (tmp_path / "root").mkdir()
        (tmp_path / "root2").mkdir()
        with pytest.raises(SourceConfigError, match="not inside"):
            check_path(str(tmp_path / "root2"), [str(tmp_path / "root")])

    def test_a_symlink_inside_the_root_that_leads_out_is_refused(self, tree):
        """SRC-06"""
        root, _, outside = tree
        os.symlink(outside, root / "escape")
        with pytest.raises(SourceConfigError, match="not inside"):
            check_path(str(root / "escape"), [str(root)])

    def test_a_file_is_not_a_directory(self, tree):
        """SRC-07"""
        root, docs, _ = tree
        with pytest.raises(SourceConfigError, match="not a directory"):
            check_path(str(docs / "a.md"), [str(root)])

    def test_the_root_itself_and_below_are_allowed(self, tree):
        """SRC-08"""
        root, docs, _ = tree
        assert check_path(str(root), [str(root)]) == os.path.realpath(root)
        cfg = validate_config({"path": str(docs) + "/", "include": [" *.md "]}, [str(root)])
        assert cfg == {"path": str(docs), "include": ["*.md"], "exclude": []}

    @pytest.mark.parametrize("pats", ["*.md", [""], [1], ["x"] * 51])
    def test_patterns_must_be_a_short_list_of_globs(self, tree, pats):
        """SRC-09"""
        root, docs, _ = tree
        with pytest.raises(SourceConfigError):
            validate_config({"path": str(docs), "exclude": pats}, [str(root)])

    def test_a_root_removed_from_config_stops_the_source(self, tree):
        """SRC-10 -- the path is checked against the roots configured at each run."""
        root, docs, _ = tree
        src = DirectorySource({"path": str(docs)}, [str(root / "elsewhere")])
        with pytest.raises(SourceConfigError):
            src.list_items()


class TestListing:
    def test_lists_regular_files_by_relative_path(self, tree):
        """SRC-11 -- hidden entries and refused types are not listed."""
        root, docs, _ = tree
        listing = DirectorySource({"path": str(docs)}, [str(root)]).list_items()
        assert _keys(listing) == ["a.md", "sub/b.txt"]
        assert listing.complete
        a = listing.items[0]
        st = os.stat(docs / "a.md")
        assert (a.name, a.size, a.version, a.error) == ("a.md", 5, f"{st.st_mtime_ns}:5", None)

    def test_symlink_inside_the_root_is_followed(self, tree):
        """SRC-12"""
        root, docs, _ = tree
        other = root / "shared"
        other.mkdir()
        (other / "s.md").write_text("shared")
        os.symlink(other, docs / "linked")
        os.symlink(other / "s.md", docs / "alias.md")
        keys = _keys(DirectorySource({"path": str(docs)}, [str(root)]).list_items())
        assert "linked/s.md" in keys and "alias.md" in keys

    def test_symlink_out_of_the_root_is_skipped_and_reported(self, tree):
        """SRC-13"""
        root, docs, outside = tree
        os.symlink(outside, docs / "out")
        os.symlink(outside / "secret.md", docs / "secret.md")
        listing = DirectorySource({"path": str(docs)}, [str(root)]).list_items()
        assert _keys(listing) == ["a.md", "sub/b.txt"]
        assert any("outside the directory root" in p for p in listing.problems)
        assert listing.complete  # skipping is a decision, not a gap in the listing

    def test_symlink_loop_is_visited_once(self, tree):
        """SRC-14"""
        root, docs, _ = tree
        os.symlink(docs, docs / "sub" / "loop")
        keys = _keys(DirectorySource({"path": str(docs)}, [str(root)]).list_items())
        assert keys.count("a.md") == 1 and len(keys) == 2

    def test_fifo_is_not_listed(self, tree):
        """SRC-15"""
        root, docs, _ = tree
        os.mkfifo(docs / "pipe.md")
        listing = DirectorySource({"path": str(docs)}, [str(root)]).list_items()
        assert "pipe.md" not in _keys(listing)
        assert any("not a regular file" in p for p in listing.problems)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
    def test_unreadable_directory_makes_the_listing_incomplete(self, tree):
        """SRC-16"""
        root, docs, _ = tree
        os.chmod(docs / "sub", 0)
        try:
            listing = DirectorySource({"path": str(docs)}, [str(root)]).list_items()
        finally:
            os.chmod(docs / "sub", 0o755)
        assert not listing.complete

    def test_unreadable_directory_makes_the_listing_incomplete_any_user(self, tree, monkeypatch):
        """SRC-17 -- the same, by making scandir fail for one directory."""
        root, docs, _ = tree
        real = os.scandir

        def scandir(path):
            if str(path).endswith("/sub"):
                raise PermissionError(13, "Permission denied")
            return real(path)
        monkeypatch.setattr(os, "scandir", scandir)
        listing = DirectorySource({"path": str(docs)}, [str(root)]).list_items()
        assert not listing.complete and _keys(listing) == ["a.md"]

    def test_too_large_file_is_listed_with_an_error(self, tree, monkeypatch):
        """SRC-18"""
        from db.filedb import FileDB
        root, docs, _ = tree
        monkeypatch.setattr(FileDB, "MAX_FILE_SIZE", 4)
        items = {i.key: i for i in DirectorySource({"path": str(docs)}, [str(root)]).list_items().items}
        assert "exceeds" in items["a.md"].error and "exceeds" not in (items["sub/b.txt"].error or "x")

    def test_include_and_exclude(self, tree):
        """SRC-19 -- a pattern without "/" matches the name at any depth."""
        root, docs, _ = tree
        (docs / "sub" / "c.md").write_text("c")
        only_md = DirectorySource({"path": str(docs), "include": ["*.md"]}, [str(root)])
        assert _keys(only_md.list_items()) == ["a.md", "sub/c.md"]
        no_sub = DirectorySource({"path": str(docs), "exclude": ["sub/*"]}, [str(root)])
        assert _keys(no_sub.list_items()) == ["a.md"]


class TestOpen:
    def test_reads_a_listed_file(self, tree):
        """SRC-20"""
        root, docs, _ = tree
        src = DirectorySource({"path": str(docs)}, [str(root)])
        item = src.list_items().items[0]
        with src.open_item(item) as fh:
            assert fh.read() == b"alpha"

    def test_a_file_swapped_for_a_symlink_out_is_refused(self, tree):
        """SRC-21 -- listed as a file, replaced by a link to outside before it is read."""
        root, docs, outside = tree
        src = DirectorySource({"path": str(docs)}, [str(root)])
        item = src.list_items().items[0]
        os.unlink(docs / "a.md")
        os.symlink(outside / "secret.md", docs / "a.md")
        with pytest.raises(SourceItemError, match="outside"):
            src.open_item(item)

    def test_a_file_swapped_for_a_fifo_is_refused(self, tree):
        """SRC-22 -- and the read does not hang on it."""
        root, docs, _ = tree
        src = DirectorySource({"path": str(docs)}, [str(root)])
        item = src.list_items().items[0]
        os.unlink(docs / "a.md")
        os.mkfifo(docs / "a.md")
        with pytest.raises(SourceItemError, match="not a regular file"):
            src.open_item(item)

    @pytest.mark.parametrize("key", ["../outside/secret.md", "/etc/hostname"])
    def test_a_key_that_leaves_the_source_is_refused(self, tree, key):
        """SRC-23"""
        root, docs, _ = tree
        src = DirectorySource({"path": str(docs)}, [str(root)])
        with pytest.raises(SourceItemError):
            src.open_item(ListedItem(key=key, name=key, version="1:1"))
