"""The parsed document behind a file's chunks, for the console's side-by-side view (#84).

Indexing keeps, next to each stored file, ``<file id>.view.json.gz``:

    {"version": 1,
     "text":   the document as Folio read it (the text every chunk was cut from),
     "blocks": [{"start", "end", "kind": "heading"|"text"|"table", "level"?, "page"?, "table"?}],
     "tables": [{"rows", "cols", "header_rows", "cells": [[row, col, row span, col span, text, flags]],
                 "row_spans": [[start, end] | null per row], "body": [start, end] | null}],
     "chunks": {leaf node id: [start, end]}}

Offsets are character offsets into ``text``. A chunk's span is where its passage lies:
the chunk text is the document text (prefixes and breadcrumbs are stored apart), but
the chunker joins merged pieces with one newline, drops blank lines and repeats a
table's header row on its continuation pieces. A span is kept only when the passage,
with whitespace and heading lines ignored, equals the chunk text (``locate_spans``);
a chunk that cannot be placed has no span rather than a guessed one.

Tables are stored as their structure (cells with spans and header flags), so the
console draws them as tables on both sides; ``row_spans`` says where each row's text
lies, which tells the rows a chunk holds when a table is split over several chunks.

The file lives in the folder's storage directory, so a backup carries it, deleting
the file or the folder removes it, and a folder export ships it as
``files/<file id>.view.json.gz`` (older Folio versions ignore that entry). Files indexed
before this file existed have none: the console maps their chunks to pages only.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import tempfile
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.log import get_api_logger

logger = get_api_logger()

VIEW_VERSION = 1
VIEW_SUFFIX = ".view.json.gz"
_SEP = "\n\n"
# Cell flags
COLUMN_HEADER = 1
ROW_HEADER = 2

_MD_SEPARATOR = re.compile(r'^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$')
_WS = re.compile(r"\s+")
_PARAGRAPH = re.compile(r"\S(?:.*\S)?(?:\n[ \t]*\S.*)*")


def _clean(text: str) -> str:
    from src.domain.rag.document_loader import clean_text
    return clean_text(text)


# ---------------------------------------------------------------- building a view

class ViewBuilder:
    """Blocks appended in reading order, separated by a blank line."""

    def __init__(self) -> None:
        self._parts: List[str] = []
        self._pos = 0
        self.blocks: List[Dict[str, Any]] = []
        self.tables: List[Dict[str, Any]] = []

    def add(self, text: str, kind: str = "text", *, page: Optional[int] = None,
            level: Optional[int] = None) -> Optional[int]:
        """Append a block; returns its start offset (None for empty text)."""
        if not text:
            return None
        if self._parts:
            self._parts.append(_SEP)
            self._pos += len(_SEP)
        start = self._pos
        self._parts.append(text)
        self._pos += len(text)
        block: Dict[str, Any] = {"start": start, "end": self._pos, "kind": kind}
        if page is not None:
            block["page"] = int(page)
        if level is not None:
            block["level"] = int(level)
        self.blocks.append(block)
        return start

    def add_table(self, text: str, table: Dict[str, Any],
                  body: Optional[Tuple[int, int]], rows: Sequence[Optional[Tuple[int, int]]],
                  *, page: Optional[int] = None) -> None:
        """Append a table block. ``body`` and ``rows`` are offsets inside ``text``."""
        start = self.add(text, "table", page=page)
        if start is None:
            return
        self.blocks[-1]["table"] = len(self.tables)
        table = dict(table)
        table["body"] = [start + body[0], start + body[1]] if body else None
        table["row_spans"] = [[start + r[0], start + r[1]] if r else None for r in rows]
        self.tables.append(table)

    def build(self) -> Dict[str, Any]:
        return {"version": VIEW_VERSION, "text": "".join(self._parts),
                "blocks": self.blocks, "tables": self.tables}


def _table_from_docling(item: Any) -> Optional[Dict[str, Any]]:
    """Rows, columns, header rows and cells (with spans and header flags) of a TableItem."""
    data = getattr(item, "data", None)
    if data is None or not data.num_rows or not data.num_cols:
        return None
    cells = []
    for c in data.table_cells:
        flags = (COLUMN_HEADER if c.column_header else 0) | (ROW_HEADER if c.row_header else 0)
        cells.append([c.start_row_offset_idx, c.start_col_offset_idx,
                      max(1, c.end_row_offset_idx - c.start_row_offset_idx),
                      max(1, c.end_col_offset_idx - c.start_col_offset_idx),
                      _clean(c.text or ""), flags])
    cells.sort(key=lambda x: (x[0], x[1]))
    return {"rows": data.num_rows, "cols": data.num_cols,
            "header_rows": data._count_column_header_rows(), "cells": cells}


def _triplet_rows(item: Any, doc: Any) -> Optional[Tuple[str, List[Tuple[int, str]]]]:
    """The chunker's triplet text of a table, row by row: ``(whole text, [(grid row, row
    text)])``, rebuilt the way docling's TripletTableSerializer writes it. None for the
    shapes it writes differently (header-only, single row and column, flattened)."""
    try:
        df = item.export_to_dataframe(doc=doc)
        n_headers = item.data._count_column_header_rows()
    except Exception:
        return None
    if df.shape[0] < 1 or df.shape[1] < 1:
        return None
    rows: List[Tuple[int, str]] = []
    if df.shape[1] == 1:
        name = str(df.iloc[0, 0]).strip()
        values = [str(v).strip() for v in df.iloc[1:, 0].to_list()]
        rows = [(n_headers + 1 + k, f"{name} = {v}") for k, v in enumerate(values)]
    else:
        labels = [str(x).strip() for x in df.iloc[:, 0].to_list()]
        cols = [str(x).strip() for x in df.columns]
        for i in range(df.shape[0]):
            parts = [f"{labels[i]}, {cols[j]} = {str(df.iloc[i, j]).strip()}"
                     for j in range(1, df.shape[1])]
            rows.append((n_headers + i, ". ".join(parts)))
    if not rows:
        return None
    return ". ".join(r for _, r in rows), rows


def _place_rows(text: str, item: Any, doc: Any
                ) -> Tuple[Optional[Tuple[int, int]], Dict[int, Tuple[int, int]]]:
    """Where the table's triplet text and each of its rows lie inside ``text`` (a chunk's
    cleaned text): ``(body, {grid row: (start, end)})``; nothing when it is not found."""
    triplet = _triplet_rows(item, doc)
    if triplet is None:
        return None, {}
    whole, rows = triplet
    whole = _clean(whole)
    at = text.find(whole)
    if at < 0:
        return None, {}
    placed: Dict[int, Tuple[int, int]] = {}
    cursor = at
    for grid_row, row_text in rows:
        row_text = _clean(row_text)
        pos = text.find(row_text, cursor, at + len(whole))
        if pos < 0:
            return (at, at + len(whole)), {}
        placed[grid_row] = (pos, pos + len(row_text))
        cursor = pos + len(row_text)
    return (at, at + len(whole)), placed


def view_from_docling(raw_chunks: Iterable[Any], doc: Any) -> Dict[str, Any]:
    """The view of a DoclingDocument, built from the HierarchicalChunker chunks the
    leaves are cut from: each chunk's cleaned text is one block, a heading block comes
    before the chunks of a new section, a table chunk keeps the table's structure."""
    from src.domain.rag.docling_loader import _chunk_provenance, _doc_item_kind

    b = ViewBuilder()
    prev: List[str] = []
    for chunk in raw_chunks:
        raw = getattr(chunk, "text", None) or ""
        if not raw.strip():
            continue
        text = _clean(raw.strip())
        prov = _chunk_provenance(chunk, doc)
        page = prov.get("page_no")
        heads = [str(h).strip() for h in (prov.get("headings") or []) if str(h).strip()]
        same = 0
        while same < min(len(prev), len(heads)) and prev[same] == heads[same]:
            same += 1
        for level in range(same, len(heads)):
            b.add(_clean(heads[level]), "heading", level=level + 1, page=page)
        prev = heads
        items = list(getattr(getattr(chunk, "meta", None), "doc_items", None) or [])
        table_item = next((it for it in items if _doc_item_kind(it) == "table"), None)
        table = _table_from_docling(table_item) if table_item is not None else None
        if table is None:
            b.add(text, page=page)
            continue
        body, placed = _place_rows(text, table_item, doc)
        rows = [placed.get(r) for r in range(table["rows"])]
        b.add_table(text, table, body, rows, page=page)
    return b.build()


def view_from_markdown_table(markdown: str) -> Optional[Dict[str, Any]]:
    """The view of one Markdown pipe table (a CSV file): one table block, the first
    line its header row, one grid row per following line."""
    lines = markdown.split("\n")
    if len(lines) < 2 or not _MD_SEPARATOR.match(lines[1]):
        return None

    def cells(line: str) -> List[str]:
        body = line.strip()
        body = body[1:] if body.startswith("|") else body
        body = body[:-1] if body.endswith("|") and not body.endswith("\\|") else body
        return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", body)]

    grid = [cells(lines[0])] + [cells(line) for line in lines[2:]]
    width = max(len(r) for r in grid)
    table = {"rows": len(grid), "cols": width, "header_rows": 1,
             "cells": [[r, c, 1, 1, (row[c] if c < len(row) else ""), COLUMN_HEADER if r == 0 else 0]
                       for r, row in enumerate(grid) for c in range(width)]}
    offsets, pos = [], 0
    for line in lines:
        offsets.append((pos, pos + len(line)))
        pos += len(line) + 1
    rows = [offsets[0]] + offsets[2:]
    b = ViewBuilder()
    b.add_table(markdown, table, (0, len(markdown)), rows)
    return b.build()


def view_from_text(text: str) -> Dict[str, Any]:
    """The view of plain text (txt, transcripts, other readers): the cleaned text as it
    is, one block per paragraph."""
    text = _clean(text or "")
    blocks = [{"start": m.start(), "end": m.end(), "kind": "text"} for m in _PARAGRAPH.finditer(text)]
    return {"version": VIEW_VERSION, "text": text, "blocks": blocks, "tables": []}


# ---------------------------------------------------------------- chunk spans

def _squash(text: str) -> str:
    return _WS.sub("", text)


def _without_headings(text: str, start: int, end: int, headings: List[Tuple[int, int]]) -> str:
    out, pos = [], start
    for hs, he in headings:
        if he <= start or hs >= end:
            continue
        out.append(text[pos:max(pos, hs)])
        pos = max(pos, he)
    out.append(text[pos:end])
    return "".join(out)


def _strip_repeated_header(text: str, content: str, cursor: int) -> str:
    """A continuation piece of a Markdown table starts with the header row and its
    separator again; drop them when the header does not come next in the document."""
    lines = content.split("\n")
    if len(lines) < 3 or "|" not in lines[0] or not _MD_SEPARATOR.match(lines[1]):
        return content
    header_at = text.find(lines[0], cursor)
    row_at = text.find(lines[2][:80], cursor)
    if row_at >= 0 and (header_at < 0 or row_at < header_at):
        return "\n".join(lines[2:])
    return content


def locate_spans(view: Dict[str, Any], leaf_texts: Sequence[str]) -> List[Optional[List[int]]]:
    """Each leaf's passage in ``view["text"]``, in order: ``[start, end]`` or None.

    Leaves come in document order, so each is searched from where the previous one
    ended, within a bounded window: its first line gives the start, its last line the
    end. The span is kept only if the passage equals the leaf text once whitespace and
    heading blocks are ignored."""
    text = view.get("text") or ""
    headings = [(b["start"], b["end"]) for b in view.get("blocks") or [] if b.get("kind") == "heading"]
    spans: List[Optional[List[int]]] = []
    cursor = 0
    for leaf in leaf_texts:
        content = (leaf or "").strip()
        if not content:
            spans.append(None)
            continue
        content = _strip_repeated_header(text, content, cursor)
        lines = content.split("\n")
        limit = cursor + 2 * len(content) + 50_000
        head = lines[0].strip()[:80]
        start = text.find(head, cursor, limit)
        if start < 0:
            spans.append(None)
            continue
        tail = lines[-1].strip()[-80:]
        end_at = text.find(tail, max(start, start + len(content) - len(tail) - len(lines)), limit)
        if end_at < 0:
            end_at = text.find(tail, start, limit)
        end = end_at + len(tail) if end_at >= 0 else -1
        if end <= start or _squash(_without_headings(text, start, end, headings)) != _squash(content):
            spans.append(None)
            continue
        spans.append([start, end])
        cursor = end
    return spans


# ---------------------------------------------------------------- storage

def view_path(stored_file: Path) -> Path:
    """The view file next to a stored file."""
    stored_file = Path(stored_file)
    return stored_file.with_name(stored_file.name + VIEW_SUFFIX)


def write_view(stored_file: Path, view: Dict[str, Any]) -> bool:
    """Write the view next to ``stored_file`` (atomically). False, and nothing written,
    when the stored file is gone (deleted while it was indexed)."""
    stored_file = Path(stored_file)
    if not stored_file.is_file():
        return False
    target = view_path(stored_file)
    fd, tmp = tempfile.mkstemp(prefix=".view-", dir=stored_file.parent)
    try:
        with os.fdopen(fd, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


def remove_view(stored_file: Path) -> None:
    view_path(stored_file).unlink(missing_ok=True)


def read_view(stored_file: Path) -> Optional[Dict[str, Any]]:
    """The stored view, or None when there is none (indexed before views were kept) or
    it is of another version or unreadable (logged)."""
    path = view_path(stored_file)
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rb") as f:
            view = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError) as e:
        logger.warning(f"[DOC_VIEW] unreadable view {path.name}: {e}")
        return None
    if not isinstance(view, dict) or view.get("version") != VIEW_VERSION:
        logger.warning(f"[DOC_VIEW] {path.name} has version {view.get('version') if isinstance(view, dict) else '?'}; "
                       f"this Folio reads {VIEW_VERSION}")
        return None
    return view


# ---------------------------------------------------------------- the console payload

WINDOW_CHARS = 200_000


def _overlaps(a: Sequence[int], b_start: int, b_end: int) -> bool:
    return a[0] < b_end and b_start < a[1]


def _table_rows(table: Dict[str, Any], start: int, end: int) -> Optional[List[int]]:
    """Grid rows (not header rows) whose text overlaps [start, end); None when the
    table's rows were not placed."""
    spans = table.get("row_spans") or []
    header = int(table.get("header_rows") or 0)
    if not any(spans[header:]):
        return None
    return [r for r, sp in enumerate(spans) if r >= header and sp and _overlaps(sp, start, end)]


def _cells_for_rows(table: Dict[str, Any], rows: Sequence[int]) -> List[list]:
    keep = set(rows) | set(range(int(table.get("header_rows") or 0)))
    return [c for c in table["cells"] if any(r in keep for r in range(c[0], c[0] + c[2]))]


def _segments(view: Dict[str, Any], span: Sequence[int], parts: Dict[Tuple[int, int], Tuple[int, int]],
              ) -> List[Dict[str, Any]]:
    """What a chunk holds, block by block: text slices, headings and table rows."""
    text = view["text"]
    s, e = span
    blocks = view["blocks"]
    starts = view.get("_starts") or [b["start"] for b in blocks]
    out: List[Dict[str, Any]] = []
    for block in blocks[max(0, bisect_right(starts, s) - 1):]:
        if block["start"] >= e:
            break
        if not _overlaps((block["start"], block["end"]), s, e):
            continue
        a, b = max(s, block["start"]), min(e, block["end"])
        if block.get("kind") != "table":
            seg = {"kind": block.get("kind", "text"), "text": text[a:b]}
            if block.get("level"):
                seg["level"] = block["level"]
            out.append(seg)
            continue
        t_idx = block["table"]
        table = view["tables"][t_idx]
        body = table.get("body")
        rows = _table_rows(table, a, b)
        whole = body is not None and a <= body[0] and b >= body[1]
        if body and a < body[0]:
            out.append({"kind": "text", "text": text[a:body[0]].strip()})
        if rows is None and not whole:
            # Rows not placed and only part of the table: show the text as stored.
            out.append({"kind": "text", "text": text[a:b]})
            continue
        if rows is None or whole:
            rows = list(range(int(table.get("header_rows") or 0), table["rows"]))
        part, count = parts.get((t_idx, s), (1, 1))
        out.append({"kind": "table", "table": t_idx, "part": part, "parts": count,
                    "rows": rows, "header_rows": int(table.get("header_rows") or 0),
                    "cols": table["cols"], "cells": _cells_for_rows(table, rows)})
        if body and b > body[1]:
            out.append({"kind": "text", "text": text[body[1]:b].strip()})
    return [seg for seg in out if seg["kind"] == "table" or seg["text"].strip()]


def _table_parts(view: Dict[str, Any], spans: List[List[int]]) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """(table, chunk start) -> (part number, number of parts) for tables split over chunks."""
    out: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for block in view["blocks"]:
        if block.get("kind") != "table":
            continue
        hits = sorted(sp[0] for sp in spans if _overlaps(sp, block["start"], block["end"]))
        for k, start in enumerate(hits):
            out[(block["table"], start)] = (k + 1, len(hits))
    return out


def _window(view: Dict[str, Any], start: int, size: int) -> Dict[str, Any]:
    """Whole blocks from the one holding ``start``, up to ``size`` characters (at least
    one block), with the tables they draw."""
    blocks = view["blocks"]
    text = view["text"]
    first = 0
    for i, block in enumerate(blocks):
        if block["end"] > start:
            first = i
            break
    else:
        first = max(0, len(blocks) - 1)
    out, tables = [], {}
    begin = blocks[first]["start"] if blocks else 0
    stop = begin
    for block in blocks[first:]:
        if out and block["end"] - begin > size:
            break
        entry = dict(block)
        entry["text"] = text[block["start"]:block["end"]]
        if block.get("kind") == "table":
            tables[str(block["table"])] = view["tables"][block["table"]]
        out.append(entry)
        stop = block["end"]
    prev_start = None
    if first > 0:
        # The window that ends right before this one: as many whole blocks as fit.
        back = first - 1
        while back > 0 and blocks[first - 1]["end"] - blocks[back - 1]["start"] <= size:
            back -= 1
        prev_start = blocks[back]["start"]
    next_start = blocks[first + len(out)]["start"] if first + len(out) < len(blocks) else None
    return {"start": begin, "end": stop, "blocks": out, "tables": tables,
            "prev": prev_start, "next": next_start}


def viewer_payload(view: Optional[Dict[str, Any]], rows: List[Dict[str, Any]], *,
                   start: int = 0, window_chars: int = WINDOW_CHARS) -> Dict[str, Any]:
    """The console's side-by-side payload: the document window and the chunks, each
    with its span and what it holds (``segments``), or page-only mode without a view."""
    chunks = [dict(r) for r in rows]
    if view is None:
        for c in chunks:
            c["span"] = None
            c["segments"] = None
        return {"mode": "pages", "text_length": None, "window": None, "chunks": chunks}
    mapping = view.get("chunks") or {}
    spans = [mapping.get(c.get("node_id")) for c in chunks]
    placed = [sp for sp in spans if sp]
    parts = _table_parts(view, placed)
    view["_starts"] = [b["start"] for b in view.get("blocks") or []]
    for c, sp in zip(chunks, spans):
        c["span"] = sp
        c["segments"] = _segments(view, sp, parts) if sp else None
    return {"mode": "passages", "text_length": len(view.get("text") or ""),
            "window": _window(view, max(0, int(start)), window_chars), "chunks": chunks}
