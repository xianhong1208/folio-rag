"""A directory on the server as a folder source.

Which directories may be read is set in config only (``rag.sources.directory_roots``,
absolute paths; empty = the feature is off), and only ``rag:admin`` may add a
directory source (checked by the route). The rules here keep every read inside a
configured root:

- the source path is absolute, has no ``..`` part, and resolves (symlinks followed)
  to a directory at or below a configured root; this is checked when the source is
  added and again at every run, against the roots configured then;
- the walk follows a symlink only when its target resolves inside that root, and
  visits each real directory once (no symlink loops);
- only regular files are listed: FIFOs, sockets and devices are skipped, and a file is
  opened with ``O_NOFOLLOW | O_NONBLOCK`` and checked with ``fstat`` again before it is
  read;
- names starting with "." (hidden files and directories, ``.git``) are skipped;
- a file type uploads refuse is skipped; a file over the upload size limit or with a
  name over 255 characters is listed with an error and never read.

The item key is the file's path relative to the source directory (``/``-separated),
which is also the file's name in the folder. The change token is the file's mtime (ns)
and size.
"""

from __future__ import annotations

import fnmatch
import os
import stat
import unicodedata
from pathlib import PurePosixPath
from typing import BinaryIO, Iterable, List, Optional, Sequence

from src.domain.sources.base import (ListedItem, Listing, SourceConfigError,
                                     SourceItemError)

KIND = "directory"
# Names listed in a run summary, at most.
MAX_PROBLEMS = 20
MAX_NAME_LEN = 255
MAX_PATTERNS = 50


def configured_roots() -> List[str]:
    """``rag.sources.directory_roots`` from the live config ([] when unset)."""
    from src.config.config_manager import Config
    rag = getattr(Config.get_config_model(), "rag", None)
    sources = getattr(rag, "sources", None)
    return list(getattr(sources, "directory_roots", None) or [])


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _root_for(real_path: str, roots: Iterable[str]) -> Optional[str]:
    """The real path of the configured root that holds ``real_path``, or None."""
    for root in roots:
        real_root = os.path.realpath(root)
        if _inside(real_path, real_root):
            return real_root
    return None


def _patterns(raw, label: str) -> List[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_PATTERNS or not all(
            isinstance(p, str) and p.strip() and len(p) <= 255 for p in raw):
        raise SourceConfigError(
            f"{label} must be a list of at most {MAX_PATTERNS} non-empty glob patterns")
    return [p.strip() for p in raw]


def check_path(path, roots: Sequence[str]) -> str:
    """The source path's real path when it may be read; SourceConfigError otherwise."""
    if not roots:
        raise SourceConfigError(
            "Directory sources are off: no rag.sources.directory_roots are configured")
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise SourceConfigError("path must be a non-empty string")
    if not os.path.isabs(path):
        raise SourceConfigError("path must be absolute")
    if ".." in PurePosixPath(path).parts:
        raise SourceConfigError("path must not contain '..'")
    real = os.path.realpath(path)
    if _root_for(real, roots) is None:
        raise SourceConfigError("path is not inside a configured directory root")
    if not os.path.isdir(real):
        raise SourceConfigError("path is not a directory")
    return real


def validate_config(raw, roots: Sequence[str]) -> dict:
    """The stored settings of a new directory source: ``{path, include, exclude}``."""
    if not isinstance(raw, dict):
        raise SourceConfigError("config must be an object")
    path = raw.get("path")
    check_path(path, roots)
    return {"path": os.path.normpath(path),
            "include": _patterns(raw.get("include"), "include"),
            "exclude": _patterns(raw.get("exclude"), "exclude")}


def _matches(rel: str, patterns: List[str]) -> bool:
    """A pattern without "/" matches the file name at any depth; one with "/" matches
    the whole relative path."""
    name = rel.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(rel if "/" in p else name, p) for p in patterns)


def _item_error(name: str, size: int, max_bytes: int) -> Optional[str]:
    if len(name) > MAX_NAME_LEN:
        return f"name longer than {MAX_NAME_LEN} characters"
    if any(unicodedata.category(ch) in ("Cc", "Cf") for ch in name):
        return "name contains control characters"
    if size > max_bytes:
        from db.filedb import file_too_large_message
        return file_too_large_message(max_bytes)
    return None


class DirectorySource:
    kind = KIND
    prune_after_misses = 1

    def __init__(self, config: dict, roots: Sequence[str]):
        self.path = config.get("path")
        self.include = list(config.get("include") or [])
        self.exclude = list(config.get("exclude") or [])
        self.roots = list(roots)

    def _real_root_and_dir(self):
        real_dir = check_path(self.path, self.roots)
        return _root_for(real_dir, self.roots), real_dir

    def _wanted(self, rel: str) -> bool:
        from db.filedb import FileDB
        if self.include and not _matches(rel, self.include):
            return False
        if self.exclude and _matches(rel, self.exclude):
            return False
        ext = PurePosixPath(rel).suffix.lower().lstrip(".")
        return ext in FileDB.ALLOWED_EXTENSIONS

    def list_items(self) -> Listing:
        from db.filedb import FileDB
        real_root, real_dir = self._real_root_and_dir()
        listing = Listing()

        def problem(msg: str, incomplete: bool = False) -> None:
            if incomplete:
                listing.complete = False
            if len(listing.problems) < MAX_PROBLEMS:
                listing.problems.append(msg)

        top = os.stat(real_dir)
        seen = {(top.st_dev, top.st_ino)}
        stack = [(real_dir, "")]
        while stack:
            current, rel_dir = stack.pop()
            try:
                with os.scandir(current) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError as e:
                problem(f"{rel_dir or '.'}: cannot read the directory ({e.strerror})", True)
                continue
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                try:
                    if entry.is_symlink():
                        target = os.path.realpath(entry.path)
                        if not _inside(target, real_root):
                            problem(f"{rel}: symlink leads outside the directory root, skipped")
                            continue
                        st = os.stat(target)
                        real = target
                    else:
                        st = entry.stat(follow_symlinks=False)
                        real = entry.path
                except OSError as e:
                    problem(f"{rel}: cannot be read ({e.strerror})", True)
                    continue
                if stat.S_ISDIR(st.st_mode):
                    if (st.st_dev, st.st_ino) not in seen:
                        seen.add((st.st_dev, st.st_ino))
                        stack.append((real, rel))
                    continue
                if not stat.S_ISREG(st.st_mode):
                    problem(f"{rel}: not a regular file, skipped")
                    continue
                if not self._wanted(rel):
                    continue
                name = unicodedata.normalize("NFC", rel)
                listing.items.append(ListedItem(
                    key=rel, name=name, version=f"{st.st_mtime_ns}:{st.st_size}",
                    size=st.st_size, error=_item_error(name, st.st_size, FileDB.MAX_FILE_SIZE)))
        listing.items.sort(key=lambda i: i.key)
        return listing

    def open_item(self, item: ListedItem) -> BinaryIO:
        real_root, real_dir = self._real_root_and_dir()
        if ".." in PurePosixPath(item.key).parts or item.key.startswith("/"):
            raise SourceItemError(f"{item.key}: not a path inside the source")
        real = os.path.realpath(os.path.join(real_dir, item.key))
        if not _inside(real, real_root):
            raise SourceItemError(f"{item.key}: leads outside the directory root")
        try:
            fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError as e:
            raise SourceItemError(f"{item.key}: cannot be opened ({e.strerror})") from None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SourceItemError(f"{item.key}: not a regular file")
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
