"""Editing one chunk from the console (#86): src/adapter/chunk_edit.py, src/domain/rag/chunk_edit.py
and the PATCH / edited-chunks routes.

Requirement checked: the saved chunk is embedded and keyword-indexed by the same retrieval
text indexing would build (context + breadcrumb + text), with the file's own embedding
model; an edit is refused (and nothing written) when that model, its embedding key or
the vector length differs, when the text is empty or the file is not indexed; stale
search results are dropped; the row is marked edited and loses its content hash. The
real SQL is exercised in tests/integration/test_chunk_edit_db.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict

from src.adapter import chunk_edit as ce
from src.domain.rag import chunk_edit as dce
from src.domain.rag.chunk_edit import ChunkEditError

FOLDER = SimpleNamespace(id=7, name="docs", user_token="sub:a", vector_table_uuid="u")
FILE_ID = "9e68c18e-3209-44d3-b7e9-2211b3660d66"


def _stored_meta(**extra):
    node = TextNode(id_="L1", text="", metadata={
        "file_id": FILE_ID, "file_name": "Staff-leave.xlsx", "node_role": "leaf",
        "parent_node_id": "P1", "headings": ["Leave"], "breadcrumb": "Staff-leave › Leave",
        "context_prefix": "Old context.", "chunk_hash": "h1", "ctx_key": "k", "emb_key": "EMB",
        **extra})
    return node_to_metadata_dict(node, remove_text=True)


class _Embed:
    def __init__(self, dims=4):
        self.dims, self.texts = dims, []

    def get_text_embedding_batch(self, texts, **_):
        self.texts.extend(texts)
        return [[0.5] * self.dims for _ in texts]


class _Env:
    """A RAG context around one indexed file with one stored leaf."""

    def __init__(self, *, model="m", dim=4, recorded_model="m", recorded_dim=4, status="indexed",
                 folder_id=7, stored_dims=4, row_emb_key="EMB", embed_dims=4, fit=None):
        self.embed = _Embed(embed_dims)
        self.indexer = SimpleNamespace(
            embed_model=lambda: self.embed,
            leaf_breadcrumb=lambda name, headings: f"{name.rsplit('.', 1)[0]} › {' › '.join(headings)}",
            fit_leaf=fit or (lambda prefix, crumb, text: (prefix, crumb)),
        )
        self.record = SimpleNamespace(folder_id=folder_id, status=status, embedding_model=recorded_model,
                                      embedding_dimension=recorded_dim)
        self.invalidated = []
        self.ctx = SimpleNamespace(
            model_name=model, embed_dim=dim, indexer=self.indexer,
            indexing_service=SimpleNamespace(
                get_index_for_file=lambda fid: self.record,
                invalidate_folder_caches=lambda fid: self.invalidated.append(("cache", fid))),
            get_vector_store=lambda fid, tok, folder=None: SimpleNamespace(flat_metadata=False, use_jsonb=False),
            invalidate_query_engine_cache=lambda fid: self.invalidated.append(("engine", fid)),
        )
        self.meta = _stored_meta(emb_key=row_emb_key)
        self.stored_dims = stored_dims
        self.written = []

    def run(self, monkeypatch, *, text="New text with zebrafish.", context="New context.",
            editor="owner-a", cfg="english", written=True):
        monkeypatch.setattr(ce, "embedding_key", lambda model: "EMB")
        monkeypatch.setattr(ce, "read_leaf", lambda eng, table, fid, nid: (
            ("old text", self.meta, self.stored_dims) if nid == "L1" else None))

        def _write(engine, table, **kw):
            self.written.append(kw)
            return written
        monkeypatch.setattr(ce, "write_edit", _write)
        monkeypatch.setattr("src.domain.rag.chunk_lookup.ChunkLookup._get_engine", staticmethod(lambda vs: None))
        monkeypatch.setattr("src.domain.rag.chunk_lookup.ChunkLookup._get_table_name", staticmethod(lambda vs: "t"))
        monkeypatch.setattr("src.domain.rag.hybrid_search.configured_text_search_config", lambda: cfg)
        svc = ce.ChunkEditService(self.ctx)
        return svc.edit_chunk(folder=FOLDER, file_id=FILE_ID, node_id="L1", text=text,
                              context=context, editor=editor)


async def test_edit_embeds_and_keyword_indexes_the_retrieval_text(monkeypatch):
    env = _Env()
    out = await env.run(monkeypatch)
    expected = "New context.\nStaff-leave › Leave\nNew text with zebrafish."
    assert env.embed.texts == [expected]
    [w] = env.written
    assert w["text"] == "New text with zebrafish."
    assert w["search_text"] == expected and w["text_search_config"] == "english"
    assert w["embedding"] == [0.5] * 4
    assert w["meta"]["context_prefix"] == "New context."
    assert out["context"] == "New context." and out["edited_by"] == "owner-a"
    assert out["edited_at"] and out["context_shortened"] is False


async def test_edit_segments_the_keyword_text_in_segmented_mode(monkeypatch):
    env = _Env()
    seg = SimpleNamespace(segment_batch=lambda texts: [t.upper() for t in texts])
    monkeypatch.setattr("src.domain.rag.text_segmenter.get_segmenter", lambda: seg)
    await env.run(monkeypatch, cfg="simple")
    [w] = env.written
    assert w["search_text"] == "NEW CONTEXT.\nSTAFF-LEAVE › LEAVE\nNEW TEXT WITH ZEBRAFISH."
    assert w["text_search_config"] == "simple"


async def test_edit_drops_cached_results_of_the_folder(monkeypatch):
    from src.infrastructure.cache.cache_service import CacheService
    from src.domain.rag.index_service import IndexingService
    env = _Env()
    env.ctx.indexing_service = SimpleNamespace(
        get_index_for_file=lambda fid: env.record,
        invalidate_folder_caches=IndexingService().invalidate_folder_caches)
    cache = CacheService.get_instance()
    cache.set("query:7:abc", {"results": ["old text"]})
    cache.set("query:8:abc", {"results": ["other folder"]})
    await env.run(monkeypatch)
    assert cache.get("query:7:abc") is None
    assert cache.get("query:8:abc") is not None
    assert ("engine", 7) in env.invalidated


async def test_empty_context_removes_it(monkeypatch):
    env = _Env()
    out = await env.run(monkeypatch, context="   ")
    [w] = env.written
    assert "context_prefix" not in w["meta"]
    assert env.embed.texts == ["Staff-leave › Leave\nNew text with zebrafish."]
    assert out["context"] is None


async def test_context_shortened_to_fit_the_window_is_reported(monkeypatch):
    env = _Env(fit=lambda prefix, crumb, text: (prefix[:5], ""))
    out = await env.run(monkeypatch, context="A long context sentence.")
    assert out["context"] == "A lon" and out["context_shortened"] is True
    assert env.embed.texts == ["A lon\nNew text with zebrafish."]


@pytest.mark.parametrize("kwargs, code, status", [
    ({"recorded_model": "other-model"}, "embedding_model_changed", 409),
    ({"recorded_model": None}, "embedding_model_changed", 409),
    ({"recorded_dim": 8}, "embedding_model_changed", 409),
    ({"row_emb_key": "OTHER"}, "embedding_model_changed", 409),
    ({"embed_dims": 3, "stored_dims": 4}, "embedding_dimension_mismatch", 409),
    ({"stored_dims": 8}, "embedding_dimension_mismatch", 409),
    ({"status": "failed"}, "file_not_indexed", 409),
    ({"folder_id": 99}, "chunk_not_found", 404),
])
async def test_edit_refused_writes_nothing(monkeypatch, kwargs, code, status):
    env = _Env(**kwargs)
    with pytest.raises(ChunkEditError) as e:
        await env.run(monkeypatch)
    assert (e.value.code, e.value.status) == (code, status)
    assert env.written == [] and env.invalidated == []


async def test_model_refusal_happens_before_any_embedding_call(monkeypatch):
    env = _Env(recorded_model="other-model")
    with pytest.raises(ChunkEditError):
        await env.run(monkeypatch)
    assert env.embed.texts == []


@pytest.mark.parametrize("text", ["", "   \n\t", "\x00\x01"])
async def test_empty_text_refused(monkeypatch, text):
    env = _Env()
    with pytest.raises(ChunkEditError) as e:
        await env.run(monkeypatch, text=text)
    assert (e.value.code, e.value.status) == ("empty_text", 422)
    assert env.written == []


async def test_unknown_chunk_is_404(monkeypatch):
    env = _Env()
    monkeypatch.setattr(ce, "embedding_key", lambda model: "EMB")
    monkeypatch.setattr(ce, "read_leaf", lambda *a: None)
    monkeypatch.setattr("src.domain.rag.chunk_lookup.ChunkLookup._get_engine", staticmethod(lambda vs: None))
    monkeypatch.setattr("src.domain.rag.chunk_lookup.ChunkLookup._get_table_name", staticmethod(lambda vs: "t"))
    with pytest.raises(ChunkEditError) as e:
        await ce.ChunkEditService(env.ctx).edit_chunk(
            folder=FOLDER, file_id=FILE_ID, node_id="nope", text="x", context="", editor=None)
    assert (e.value.code, e.value.status) == ("chunk_not_found", 404)


async def test_chunk_replaced_meanwhile_is_404_and_caches_kept(monkeypatch):
    env = _Env()
    with pytest.raises(ChunkEditError) as e:
        await env.run(monkeypatch, written=False)
    assert e.value.code == "chunk_not_found" and env.invalidated == []


async def test_control_characters_are_cleaned_before_saving(monkeypatch):
    env = _Env()
    out = await env.run(monkeypatch, text="Line\x00 one\x07", context="Ctx\x01")
    assert out["text"] == "Line one" and out["context"] == "Ctx"


# -- metadata after the edit -----------------------------------------------------------


def test_edited_metadata_marks_the_row_and_keeps_the_node_in_step():
    when = datetime(2026, 12, 22, 8, 30, tzinfo=timezone.utc)
    meta = dce.edited_metadata(_stored_meta(), prefix="New context.", crumb="Staff-leave › Leave",
                               emb_key="EMB2", editor="owner-a", now=when)
    assert meta["edited_at"] == "2026-12-22T08:30:00+00:00" and meta["edited_by"] == "owner-a"
    assert "chunk_hash" not in meta  # a re-index never reuses this row's prefix / vector
    assert meta["emb_key"] == "EMB2" and meta["context_prefix"] == "New context."
    node = metadata_dict_to_node(meta)  # what the query side rebuilds
    assert node.metadata["context_prefix"] == "New context."
    assert node.metadata["edited_by"] == "owner-a" and "chunk_hash" not in node.metadata
    assert node.node_id == "L1" and node.metadata["parent_node_id"] == "P1"
    assert json.loads(meta["_node_content"])["text"] == ""


def test_edited_metadata_without_editor_or_context():
    meta = dce.edited_metadata(_stored_meta(edited_by="someone"), prefix="", crumb="",
                               emb_key="E", editor=None)
    assert "context_prefix" not in meta and "breadcrumb" not in meta
    assert "edited_by" not in meta and meta["edited_at"]


# -- the write, against a recording connection -----------------------------------------


class _Conn:
    def __init__(self, log, rows):
        self.log, self.rows = log, rows

    def execute(self, stmt, params=None):
        s = str(stmt)
        self.log.append((s, params))
        if "pg_attribute" in s:
            return SimpleNamespace(scalar=lambda: "")
        if s.startswith("UPDATE") and "embedding" in s:
            return SimpleNamespace(rowcount=self.rows["leaf"])
        if "children_node_ids" in s:
            return SimpleNamespace(first=lambda: (self.rows["children"],))
        if "ANY(:ids)" in s:
            return SimpleNamespace(fetchall=lambda: self.rows["texts"])
        return SimpleNamespace(rowcount=1)

    def commit(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Engine:
    def __init__(self, **rows):
        self.log = []
        self.rows = {"leaf": 1, "children": ["L0", "L1", "L2"],
                     "texts": [("L2", "third"), ("L0", "first"), ("L1", "edited")], **rows}

    def connect(self):
        return _Conn(self.log, self.rows)

    begin = connect


def _write(eng, **kw):
    args = dict(file_id=FILE_ID, node_id="L1", text="edited", meta={"parent_node_id": "P1"},
                embedding=[0.5, 0.25], search_text="ctx\nedited", text_search_config="simple")
    args.update(kw)
    return dce.write_edit(eng, "t", **args)


def test_write_rebuilds_the_parent_from_its_leaves_in_order():
    eng = _Engine()
    assert _write(eng) is True
    parent = [p for s, p in eng.log if s.startswith("UPDATE") and "SET text = :t WHERE" in s]
    assert parent == [{"t": "first\n\nedited\n\nthird", "pid": "P1"}]
    leaf = next(p for s, p in eng.log if s.startswith("UPDATE") and "embedding" in s)
    assert leaf["emb"] == "[0.5,0.25]" and leaf["tsv"] == "ctx\nedited" and leaf["cfg"] == "simple"


def test_write_of_a_vanished_leaf_touches_no_parent():
    eng = _Engine(leaf=0)
    assert _write(eng) is False
    assert not any("SET text = :t WHERE" in s for s, _ in eng.log)


def test_write_of_a_leaf_without_parent():
    eng = _Engine()
    assert _write(eng, meta={}) is True
    assert not any("children_node_ids" in s for s, _ in eng.log)


# -- routes -----------------------------------------------------------------------------


@pytest.fixture()
def open_client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api.router.admin_manage import router
    from src.auth.console_session import ConsoleIdentity, require_console_session
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_console_session] = lambda: ConsoleIdentity(mode="open", via="open")
    with patch("db.cached_folderdb.CachedFolderDB.get_by_id", return_value=FOLDER):
        yield TestClient(app)


_URL = f"/api/admin/manage/folders/7/files/{FILE_ID}/chunks/L1"


def test_patch_route_returns_the_saved_chunk(open_client):
    saved = {"node_id": "L1", "text": "t", "context": None}
    with patch("src.adapter.rag.get_rag_adapter") as get:
        get.return_value.edit_chunk = AsyncMock(return_value=saved)
        r = open_client.patch(_URL, json={"text": "t", "context": ""})
    assert r.status_code == 200 and r.json()["data"] == saved
    kw = get.return_value.edit_chunk.await_args.kwargs
    assert kw["folder"] is FOLDER and kw["file_id"] == FILE_ID and kw["node_id"] == "L1"


def test_patch_route_maps_refusals_to_their_code(open_client):
    with patch("src.adapter.rag.get_rag_adapter") as get:
        get.return_value.edit_chunk = AsyncMock(side_effect=ChunkEditError("embedding_model_changed", "re-index"))
        r = open_client.patch(_URL, json={"text": "t"})
    assert r.status_code == 409 and r.json()["detail"]["error"] == "embedding_model_changed"


@pytest.mark.parametrize("body", [{}, {"context": "x"}, {"text": 5}, {"text": "t", "extra": 1}])
def test_patch_route_validates_the_body(open_client, body):
    with patch("src.adapter.rag.get_rag_adapter") as get:
        r = open_client.patch(_URL, json=body)
    assert r.status_code == 422 and not get.called


def test_edited_chunks_route_counts_per_file(open_client):
    with patch("src.domain.rag.chunk_edit.edited_counts", return_value={"a": 2, "b": 1}), \
            patch("db.db.get_engine", return_value=MagicMock()):
        r = open_client.get("/api/admin/manage/folders/7/edited-chunks")
    assert r.json()["data"] == {"files": {"a": 2, "b": 1}, "total": 3}


# -- a re-index that replaced edits says so on the file ----------------------------------


@pytest.mark.parametrize("force, confirmed, edited, parse_warning, warning", [
    # Nobody confirmed (upload, pipeline change, REST without edits_confirmed): the note names N.
    (True, False, 3, None, "Re-indexing replaced 3 edited chunk(s); their edits are gone"),
    (False, False, 1, "Page 2 unreadable", "Page 2 unreadable; Re-indexing replaced 1 edited chunk(s); their edits are gone"),
    (True, False, 0, None, None),
    # The person confirmed the loss in the console: no note, so the file is not "Partial".
    (True, True, 3, None, None),
    (True, True, 2, "Page 2 unreadable", "Page 2 unreadable"),
])
async def test_reindex_that_replaced_edits_records_it(force, confirmed, edited, parse_warning, warning):
    from llama_index.core import Document
    from db.fileindexdb import FileIndexDB
    from src.adapter.rag_indexing import RAGIndexingService
    ctx = MagicMock()
    ctx.model_name = "m"
    ctx.indexer.load_document_from_file = MagicMock(return_value=Document(text="x"))
    ctx.indexer.index_document = AsyncMock(return_value={
        "leaves": 2, "parents": 1, "warning": parse_warning, "edited_replaced": edited, "pipeline_version": "3"})
    recorded = {}

    async def fake_run_db(fn, *a, **k):
        if "still_exists" in getattr(fn, "__name__", ""):
            return True
        if fn == FileIndexDB.get_indexed_models_for_folder:
            return []
        if fn is ctx.indexing_service.get_folder:
            return SimpleNamespace(name="docs", vector_table_uuid="u")
        if fn is ctx.indexing_service.record_index_success:
            recorded.update(k)
            return SimpleNamespace(index_id="i", indexed_at=datetime.now(timezone.utc))
        return None

    record = SimpleNamespace(id=FILE_ID, file_name="a.txt", file_path="p", folder_id=7,
                             mime_type="text/plain", file_size=1, content_hash=None)
    with patch("src.adapter.rag_indexing._run_db", side_effect=fake_run_db), \
            patch.object(RAGIndexingService, "_store_view"):
        await RAGIndexingService(ctx)._index_document_locked(
            file_record=record, token="t", force=force, edits_confirmed=confirmed)
    assert recorded["index_warning"] == warning


# -- edits_confirmed travels from the caller to where the note is written ----------------


@pytest.mark.parametrize("with_progress", [False, True])
@pytest.mark.parametrize("confirmed", [False, True])
async def test_index_document_forwards_edits_confirmed(with_progress, confirmed):
    from src.adapter.rag_indexing import RAGIndexingService
    svc = RAGIndexingService(MagicMock())
    with patch.object(RAGIndexingService, "_index_document_locked", new=AsyncMock(return_value="ok")) as locked:
        await svc.index_document(file_record=SimpleNamespace(id=FILE_ID), token="t", force=True,
                                 edits_confirmed=confirmed,
                                 _progress_cb=(lambda *a: None) if with_progress else None)
    assert locked.await_args.kwargs["edits_confirmed"] is confirmed


@pytest.mark.parametrize("confirmed", [False, True])
async def test_index_files_forwards_edits_confirmed(confirmed):
    from src.adapter.rag_indexing import RAGIndexingService
    ctx = MagicMock()
    rec = SimpleNamespace(id=FILE_ID, file_name="a.txt")

    async def fake_run_db(fn, *a, **k):
        return [rec] if fn is ctx.indexing_service.list_files else SimpleNamespace(name="docs")

    with patch("src.adapter.rag_indexing._run_db", side_effect=fake_run_db), \
            patch.object(RAGIndexingService, "index_document",
                         new=AsyncMock(return_value=SimpleNamespace(
                             status="indexed", num_chunks=1, message="ok", index_id="i",
                             indexed_at=None, file_id=FILE_ID))) as idx:
        await RAGIndexingService(ctx).index_files(
            file_ids=[FILE_ID], folder_id=7, token="t", force=True, edits_confirmed=confirmed)
    assert idx.await_args.kwargs["edits_confirmed"] is confirmed


@pytest.mark.parametrize("confirmed", [False, True])
async def test_rag_adapter_forwards_edits_confirmed(confirmed):
    from src.adapter.rag import RAGAdapter
    adapter = RAGAdapter.__new__(RAGAdapter)
    adapter._indexing = MagicMock()
    adapter._indexing.index_document = AsyncMock()
    adapter._indexing.index_files = AsyncMock()
    await adapter.index_document(file_record=None, token="t", force=True, edits_confirmed=confirmed)
    await adapter.index_files(file_ids=[FILE_ID], folder_id=7, token="t", force=True,
                              edits_confirmed=confirmed)
    assert adapter._indexing.index_document.await_args.kwargs["edits_confirmed"] is confirmed
    assert adapter._indexing.index_files.await_args.kwargs["edits_confirmed"] is confirmed


@pytest.mark.parametrize("query, confirmed", [("force=true", False), ("force=true&edits_confirmed=true", True)])
def test_rest_single_file_index_takes_edits_confirmed(query, confirmed):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api.dependencies.auth import extract_token
    from src.api.router import rag_indexing as ri
    from src.auth.dependencies import authenticate_request
    app = FastAPI()
    app.include_router(ri.router)
    app.dependency_overrides[extract_token] = lambda: "tok"
    app.dependency_overrides[authenticate_request] = lambda: None
    app.dependency_overrides[ri.get_file_by_id] = lambda: SimpleNamespace(
        id=FILE_ID, file_name="a.pdf", file_path="p", folder_id=1, mime_type="x", file_size=1,
        content_hash="h")
    adapter = MagicMock()
    resp = {"file_id": FILE_ID, "index_id": "i", "num_chunks": 3, "status": "indexed",
            "indexed_at": "", "message": "ok"}
    adapter.index_document = AsyncMock(
        return_value=SimpleNamespace(model_dump=lambda: dict(resp), num_chunks=3, status="indexed"))
    with patch.object(ri, "get_rag_adapter", return_value=adapter):
        r = TestClient(app).post(f"/file/{FILE_ID}/index?{query}", json={})
    assert r.status_code == 200
    assert adapter.index_document.await_args.kwargs["edits_confirmed"] is confirmed
