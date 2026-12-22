"""The parsed document behind a file's chunks and each chunk's span (#84, src/domain/rag/doc_view.py).

Every parse path is run for real (docling's format backends, the PDF text layer, the
vision path with a scripted model, CSV, plain text) through DocumentLoader and
LeafSplitter, the same steps indexing takes. The requirement checked: each chunk's span
covers exactly its passage of the stored document (first and last words, nothing of a
neighbour), tables keep their structure, and a table split over chunks is shown part by
part with every data row in exactly one part. A chunk that cannot be placed gets no span.
"""

import gzip
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from llama_index.core import Document

from src.domain.rag import doc_view as V
from src.domain.rag.document_loader import DocumentLoader
from src.domain.rag.leaf_splitter import LeafSplitter
from tests.pdf_fixtures import make_pdf

_WS = re.compile(r"\s+")


def _load(path: Path, page_parser=None):
    """(view, leaves, spans) for a file, as indexing computes them."""
    loader = DocumentLoader(leaf_chunk_size=256, embedding_model_name=None, has_context_generator=True)
    with patch("src.domain.rag.document_loader.FileStorage.resolve_path", return_value=path), \
            patch.object(DocumentLoader, "_page_parser_for", staticmethod(lambda name: page_parser)):
        doc = loader.load(file_path=str(path), file_id="f1", file_name=path.name)
    view = doc.metadata.pop("_view", None) or V.view_from_text(doc.text)
    leaves = LeafSplitter(leaf_chunk_size=256, chunk_overlap=0).split_into_leaf_documents(doc)
    spans = V.locate_spans(view, [ld.text for ld in leaves])
    return view, leaves, spans


def _words(text):
    return _WS.sub(" ", text).strip()


def _assert_spans_are_passages(view, leaves, spans):
    """Every leaf is placed; its passage starts with its first words and ends with its last."""
    assert len(leaves) > 0
    assert all(spans), [ld.text[:60] for ld, s in zip(leaves, spans) if not s]
    text = view["text"]
    prev_end = 0
    for ld, (s, e) in zip(leaves, spans):
        passage = text[s:e]
        body = ld.text.strip()
        lines = body.split("\n")
        if len(lines) > 2 and re.match(r"^\s*\|?\s*:?-+", lines[1]) and not passage.startswith(lines[0]):
            body = "\n".join(lines[2:])  # repeated table header on a continuation piece
        assert _words(passage).startswith(_words(body)[:40])
        assert _words(passage).endswith(_words(body)[-40:])
        assert s >= prev_end  # in document order, never overlapping the previous chunk
        prev_end = e


def _payload(view, leaves, spans):
    view = dict(view)
    view["chunks"] = {f"n{i}": sp for i, sp in enumerate(spans) if sp}
    rows = [{"index": i, "node_id": f"n{i}", "text": ld.text, "page": ld.metadata.get("page_no")}
            for i, ld in enumerate(leaves)]
    return V.viewer_payload(view, rows)


def _table_parts(payload):
    return [seg for c in payload["chunks"] for seg in (c["segments"] or []) if seg["kind"] == "table"]


def _assert_split_table(view, payload, table_index=0):
    parts = [p for p in _table_parts(payload) if p["table"] == table_index]
    table = view["tables"][table_index]
    assert len(parts) > 1
    assert [(p["part"], p["parts"]) for p in parts] == [(k + 1, len(parts)) for k in range(len(parts))]
    rows = [r for p in parts for r in p["rows"]]
    assert sorted(rows) == list(range(table["header_rows"], table["rows"]))  # each data row once
    for p in parts:  # every part carries the header row(s) and only its own rows
        cell_rows = {c[0] for c in p["cells"]}
        assert set(range(table["header_rows"])) <= cell_rows
        assert cell_rows - set(range(table["header_rows"])) <= set(p["rows"])
    return parts


# ---------------------------------------------------------------- each parse path

def test_docx_table_keeps_merged_cells_and_every_chunk_is_placed(tmp_path):
    import docx
    d = docx.Document()
    d.add_heading("Quarterly plan", 1)
    d.add_paragraph("This plan covers the regional rollout of the new routers. " * 25)
    d.add_heading("Budget", 2)
    t = d.add_table(rows=4, cols=3)
    for r, row in enumerate([["Region", "Q1", "Q2"], ["East", "", ""], ["North", "7", "8"], ["South", "5", "6"]]):
        for c, value in enumerate(row):
            t.cell(r, c).text = value
    t.cell(1, 1).merge(t.cell(1, 2)).text = "shared 12"
    t.cell(2, 0).merge(t.cell(3, 0)).text = "North and South"
    d.add_paragraph("Closing remarks about the budget.")
    d.save(tmp_path / "plan.docx")

    view, leaves, spans = _load(tmp_path / "plan.docx")
    _assert_spans_are_passages(view, leaves, spans)
    assert [(b["kind"], b.get("level")) for b in view["blocks"] if b["kind"] == "heading"] == \
        [("heading", 1), ("heading", 2)]
    table = view["tables"][0]
    assert (table["rows"], table["cols"], table["header_rows"]) == (4, 3, 1)
    cells = {(c[0], c[1]): c for c in table["cells"]}
    assert cells[(1, 1)][2:5] == [1, 2, "shared 12"]          # column span
    assert cells[(2, 0)][2:5] == [2, 1, "North and South"]    # row span
    assert cells[(0, 0)][5] & V.COLUMN_HEADER
    # the chunk holding the table draws the whole table, not part of one
    seg = _table_parts(_payload(view, leaves, spans))
    assert len(seg) == 1 and (seg[0]["part"], seg[0]["parts"]) == (1, 1) and seg[0]["rows"] == [1, 2, 3]


def test_markdown_table_split_over_chunks_is_shown_part_by_part(tmp_path):
    md = ("# Title\n\nIntro paragraph.\n\n## Section A\n\n" + "Sentence one in section A. " * 80
          + "\n\n| Name | Value |\n| --- | --- |\n"
          + "\n".join(f"| item {i} | {i * 3} |" for i in range(220)) + "\n\nAfter the table.\n")
    (tmp_path / "notes.md").write_text(md, encoding="utf-8")
    view, leaves, spans = _load(tmp_path / "notes.md")
    _assert_spans_are_passages(view, leaves, spans)
    payload = _payload(view, leaves, spans)
    parts = _assert_split_table(view, payload)
    # the rows a part holds are the rows its chunk's text names
    for p, c in zip(parts, [c for c in payload["chunks"] if any(s["kind"] == "table" for s in c["segments"])]):
        first = next(cell for cell in p["cells"] if cell[0] == p["rows"][0])
        assert first[4] in c["text"]


def test_xlsx_sheets_are_headings_and_every_chunk_is_placed(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Borealis plan"
    ws.append(["id", "name", "dept", "days"])
    for i in range(400):
        ws.append([i, f"Person {i}", f"Dept {i % 7}", 10 + i % 15])
    notes = wb.create_sheet("Notes")
    notes.append(["key", "value"])
    notes.append(["owner", "Ops"])
    wb.save(tmp_path / "staff.xlsx")
    view, leaves, spans = _load(tmp_path / "staff.xlsx")
    _assert_spans_are_passages(view, leaves, spans)
    headings = [view["text"][b["start"]:b["end"]] for b in view["blocks"] if b["kind"] == "heading"]
    assert headings == ["Borealis plan", "Notes"]
    _assert_split_table(view, _payload(view, leaves, spans), table_index=0)


def test_csv_header_repeated_on_each_piece_still_points_at_the_rows(tmp_path):
    (tmp_path / "staff.csv").write_text(
        "id,name,days\n" + "\n".join(f"{i},Person {i},{i % 9}" for i in range(300)) + "\n", encoding="utf-8")
    view, leaves, spans = _load(tmp_path / "staff.csv")
    assert all(ld.text.startswith("| id | name | days |") for ld in leaves)  # how CSV chunks look
    _assert_spans_are_passages(view, leaves, spans)
    parts = _assert_split_table(view, _payload(view, leaves, spans))
    # a continuation piece starts at its first data row, not at the header
    assert view["text"][spans[1][0]:].startswith("| ")
    assert not view["text"][spans[1][0]:].startswith("| id |")
    assert parts[1]["rows"][0] > 1


def test_plain_text_merged_paragraphs_are_placed(tmp_path):
    paragraphs = [f"Paragraph {i}. " + "Some words go here and there. " * (3 + i % 30) for i in range(50)]
    (tmp_path / "story.txt").write_text("\n\n".join(paragraphs), encoding="utf-8")
    view, leaves, spans = _load(tmp_path / "story.txt")
    _assert_spans_are_passages(view, leaves, spans)
    assert any(ld.text.count("Paragraph") > 1 for ld in leaves)  # merged pieces were placed too


def test_pdf_text_layer_blocks_carry_their_page(tmp_path):
    from src.domain.rag import pdf_text_layer
    make_pdf(tmp_path / "report.pdf", ["Page one text. " * 60, "Page two has more words. " * 90, "Third page."])
    view, leaves, spans = _load(tmp_path / "report.pdf", page_parser=pdf_text_layer.parse)
    _assert_spans_are_passages(view, leaves, spans)
    for ld, (s, e) in zip(leaves, spans):
        pages = {b.get("page") for b in view["blocks"] if b["start"] < e and s < b["end"]}
        assert ld.metadata["page_no"] in pages


def test_pdf_vision_table_across_two_pages_is_one_table(tmp_path):
    from tests.test_cloud_parser import _parser, _StubVision
    rows1 = "\n".join(f"| T{i} | {i * 10} |" for i in range(90))
    rows2 = "\n".join(f"| T{i} | {i * 10} |" for i in range(90, 180))
    stub = _StubVision({
        1: "# Fleet report\n\nThe fleet grew this year.\n\n| Truck | Load |\n|---|---|\n" + rows1,
        2: "| Truck | Load |\n|---|---|\n" + rows2 + "\n\nEnd of report.",
    })
    make_pdf(tmp_path / "fleet.pdf", ["one", "two"])
    view, leaves, spans = _load(tmp_path / "fleet.pdf", page_parser=_parser(stub, max_concurrency=1).parse)
    _assert_spans_are_passages(view, leaves, spans)
    assert len(view["tables"]) == 1 and view["tables"][0]["rows"] == 181
    parts = _assert_split_table(view, _payload(view, leaves, spans))
    assert {c["page"] for c in _payload(view, leaves, spans)["chunks"]} >= {1}
    assert len(parts) >= 2


# ---------------------------------------------------------------- spans are never guessed

def test_a_chunk_that_is_not_in_the_document_gets_no_span():
    view = V.view_from_text("Alpha paragraph here.\n\nBeta paragraph there.\n\nGamma closes.")
    spans = V.locate_spans(view, ["Alpha paragraph here.", "Delta is nowhere.",
                                  "Beta paragraph THERE.", "Gamma closes."])
    assert spans[0] == [0, 21]
    assert spans[1] is None and spans[2] is None  # altered text is not "close enough"
    assert view["text"][spans[3][0]:spans[3][1]] == "Gamma closes."


def test_a_span_that_would_swallow_a_neighbour_is_refused():
    # first and last lines exist, but the passage between them holds more than the chunk
    view = V.view_from_text("Start here.\n\nSomething else entirely.\n\nEnd here.")
    assert V.locate_spans(view, ["Start here.\nEnd here."]) == [None]


def test_heading_blocks_inside_a_merged_chunk_are_ignored():
    b = V.ViewBuilder()
    b.add("First part.")
    b.add("Sub heading", "heading", level=3)
    b.add("Second part.")
    view = b.build()
    assert V.locate_spans(view, ["First part.\nSecond part."]) == [[0, len(view["text"])]]


# ---------------------------------------------------------------- indexing hands the view on

class _Gen:
    cache_key = "llm|1"
    max_doc_chars = 60000

    async def generate_prefixes(self, chunks, full_document, file_name, **kw):
        return [f"This chunk is about {c[:10]}" for c in chunks]


@pytest.fixture
def indexer(monkeypatch):
    from src.domain.rag import hierarchical_indexer as hi
    stored = {}

    async def _embed(model, texts, *a, **k):
        return [[1.0, float(len(t))] for t in texts]

    monkeypatch.setattr(hi, "fetch_reusable", lambda vs, fid: {})
    monkeypatch.setattr(hi, "replace_file_chunks",
                        lambda vs, fid, nodes, *a, **k: stored.setdefault("nodes", list(nodes)))
    monkeypatch.setattr(hi, "_embed_batch_with_retry", _embed)
    monkeypatch.setattr(hi.HierarchicalIndexer, "_text_search_config", staticmethod(lambda: "english"))
    monkeypatch.setattr("src.utils.db_bootstrap.ensure_hnsw_for_table", lambda *a: False)
    monkeypatch.setattr("src.domain.rag.chunk_lookup.ChunkLookup._get_table_name", staticmethod(lambda vs: "t"))
    monkeypatch.setattr("src.domain.rag.chunk_lookup.ChunkLookup._get_engine", staticmethod(lambda vs: None))
    ix = hi.HierarchicalIndexer(leaf_chunk_size=256, context_generator=_Gen(),
                                embed_model=SimpleNamespace(model_name="e"))
    return SimpleNamespace(ix=ix, stored=stored)


async def test_index_returns_spans_keyed_by_leaf_ids_and_keeps_them_out_of_chunks(indexer):
    b = V.ViewBuilder()
    b.add("Aurora", "heading", level=1)
    b.add("The router forms a mesh network.")
    b.add("The hardware warranty is 36 months.")
    chunks = [{"text": "The router forms a mesh network.", "headings": ["Aurora"]},
              {"text": "The hardware warranty is 36 months.", "headings": ["Aurora"]}]
    doc = Document(text="# Aurora", metadata={"file_id": "F1", "file_name": "Aurora.docx",
                                             "_docling_chunks": chunks, "_view": b.build()})
    stats = await indexer.ix.index_document(doc, vector_store=object())
    leaves = [n for n in indexer.stored["nodes"] if n.metadata.get("node_role") == "leaf"]
    view = stats["view"]
    assert set(view["chunks"]) == {n.node_id for n in leaves}
    for n in leaves:
        s, e = view["chunks"][n.node_id]
        assert view["text"][s:e] == n.text  # the passage, not the prefix or the breadcrumb
        assert n.metadata["context_prefix"].startswith("This chunk is about")
        assert "_view" not in n.metadata and "chunks" not in n.metadata


async def test_index_without_a_loader_view_places_chunks_in_the_document_text(indexer):
    text = "First paragraph of the note.\n\nSecond paragraph of the note."
    doc = Document(text=text, metadata={"file_id": "F2", "file_name": "note.txt"})
    stats = await indexer.ix.index_document(doc, vector_store=object())
    assert stats["view"]["text"] == text
    assert list(stats["view"]["chunks"].values()) == [[0, len(text)]]


# ---------------------------------------------------------------- the console payload

def _sample_view():
    b = V.ViewBuilder()
    for i in range(6):
        b.add(f"Block {i} " + "x" * 40, page=i // 2 + 1)
    return b.build()


def test_pages_mode_without_a_view():
    out = V.viewer_payload(None, [{"index": 0, "node_id": "a", "text": "t", "page": 3}])
    assert out["mode"] == "pages" and out["window"] is None
    assert out["chunks"][0]["span"] is None and out["chunks"][0]["page"] == 3


def test_a_chunk_without_a_span_in_a_view_says_so():
    view = _sample_view()
    view["chunks"] = {"a": [0, 10]}
    out = V.viewer_payload(view, [{"node_id": "a", "text": "x"}, {"node_id": "gone", "text": "y"}])
    assert out["mode"] == "passages"
    assert out["chunks"][0]["span"] == [0, 10] and out["chunks"][0]["segments"][0]["kind"] == "text"
    assert out["chunks"][1]["span"] is None and out["chunks"][1]["segments"] is None


def test_the_document_is_paged_in_whole_blocks():
    view = _sample_view()
    size = view["blocks"][1]["end"] - view["blocks"][0]["start"]  # two blocks per window
    first = V.viewer_payload(view, [], window_chars=size)["window"]
    assert [b["text"][:7] for b in first["blocks"]] == ["Block 0", "Block 1"]
    assert first["prev"] is None and first["next"] == view["blocks"][2]["start"]
    # a start inside block 3 begins the window at block 3
    mid = V.viewer_payload(view, [], start=view["blocks"][3]["start"] + 5, window_chars=size)["window"]
    assert mid["blocks"][0]["start"] == view["blocks"][3]["start"]
    assert mid["prev"] == view["blocks"][1]["start"]
    last = V.viewer_payload(view, [], start=view["blocks"][5]["start"], window_chars=size)["window"]
    assert last["next"] is None and last["end"] == len(view["text"])


def test_a_window_carries_the_tables_it_draws():
    view = V.view_from_markdown_table("| a | b |\n| --- | --- |\n| 1 | 2 |")
    w = V.viewer_payload(view, [])["window"]
    assert list(w["tables"]) == ["0"] and w["tables"]["0"]["cells"][0][4] == "a"


# ---------------------------------------------------------------- storage

def test_write_read_and_remove(tmp_path):
    stored = tmp_path / "abc"
    stored.write_bytes(b"x")
    view = {"version": V.VIEW_VERSION, "text": "hi", "blocks": [], "tables": [], "chunks": {"n": [0, 2]}}
    assert V.write_view(stored, view)
    assert (tmp_path / "abc.view.json.gz").is_file()
    assert V.read_view(stored) == view
    V.remove_view(stored)
    assert V.read_view(stored) is None


def test_no_view_is_written_for_a_deleted_file(tmp_path):
    assert V.write_view(tmp_path / "gone", {"version": 1}) is False
    assert not list(tmp_path.iterdir())


def test_a_view_of_another_version_or_damaged_is_not_used(tmp_path):
    stored = tmp_path / "abc"
    with gzip.open(V.view_path(stored), "wb") as f:
        f.write(json.dumps({"version": 99, "text": ""}).encode())
    assert V.read_view(stored) is None
    V.view_path(stored).write_bytes(b"not gzip")
    assert V.read_view(stored) is None


def test_deleting_a_file_deletes_its_view(tmp_path, monkeypatch):
    from src.storage.file_storage import FileStorage
    monkeypatch.setattr(FileStorage, "STORAGE_FILE_ROOT", tmp_path)
    (tmp_path / "storage" / "o" / "f").mkdir(parents=True)
    stored = tmp_path / "storage/o/f/id1"
    stored.write_bytes(b"x")
    V.write_view(stored, {"version": 1})
    assert FileStorage.delete_file("storage/o/f/id1")
    assert list((tmp_path / "storage/o/f").iterdir()) == []


def test_indexing_stores_the_view_or_removes_a_stale_one(tmp_path, monkeypatch):
    from src.adapter.rag_indexing import RAGIndexingService
    from src.storage.file_storage import FileStorage
    monkeypatch.setattr(FileStorage, "STORAGE_FILE_ROOT", tmp_path)
    (tmp_path / "id1").write_bytes(b"x")
    view = {"version": 1, "text": "t", "blocks": [], "tables": [], "chunks": {}}
    RAGIndexingService._store_view("id1", view, "id1")
    assert V.read_view(tmp_path / "id1") == view
    RAGIndexingService._store_view("id1", None, "id1")  # this index produced no view
    assert not V.view_path(tmp_path / "id1").exists()
