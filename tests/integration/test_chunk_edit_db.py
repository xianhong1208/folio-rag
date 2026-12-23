"""Editing a chunk on a real pgvector table (#86).

A file is indexed by the real HierarchicalIndexer (deterministic FakeEmbed), then one
leaf is edited through ChunkEditService. Checked against the database: keyword search
finds the new word and no longer the old one, the stored vector is the embedding of the
new retrieval text, the parent that auto-merge returns holds the new text, other rows
are untouched, the edit is counted, and a re-index replaces it (and says so).
"""

import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from llama_index.core import Document
from sqlalchemy import text

from src.domain.rag.vector_store_manager import VectorStoreManager

_DIM = 1024


class FakeEmbed:
    model_name = "fake-embed"

    def get_text_embedding_batch(self, texts, **kwargs):
        return [self.one(t) for t in texts]

    @staticmethod
    def one(t):
        h = hashlib.sha256(t.encode("utf-8")).digest()
        return [(h[i % 32] - 128) / 128.0 for i in range(_DIM)]


class _Seg:
    name = "ws"

    def segment(self, t):
        return t

    def segment_batch(self, texts):
        return list(texts)


_DOC = "\n\n".join([
    "# Field notes",
    "## Birds\nThe pelican colony nests on the north shore every spring. " + "Shore birds gather. " * 20,
    "## Mammals\nThe giraffe herd crosses the river at dawn. " + "Grazers move slowly. " * 20,
])


def _async_engine():
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool
    from src.config.config_manager import Config
    from src.utils.db_url import resolve_db_url
    url = resolve_db_url(Config.get_database_config()).replace("postgresql://", "postgresql+asyncpg://", 1)
    return create_async_engine(url, poolclass=NullPool)


@pytest.fixture()
def env(itest_db, folder, file_row):
    from db.fileindexdb import FileIndexDB
    from src.adapter.chunk_edit import ChunkEditService
    from src.domain.rag.hierarchical_indexer import HierarchicalIndexer
    from src.domain.rag.index_service import IndexingService

    vsm = VectorStoreManager(embed_dim=_DIM)
    store = vsm.get_or_create(folder_id=folder.id, vector_table_uuid=str(folder.vector_table_uuid))
    indexer = HierarchicalIndexer(leaf_chunk_size=64, parent_target_tokens=4096, chunk_overlap=0,
                                  context_generator=None, embed_model=FakeEmbed())
    FileIndexDB.upsert_indexed(file_id=file_row.id, folder_id=folder.id, index_id=f"file_{file_row.id}",
                               vector_store_table="t", num_chunks=1, embedding_model="fake-embed",
                               chunk_size=64, chunk_overlap=0, content_hash="h", embedding_dimension=_DIM)
    ctx = SimpleNamespace(model_name="fake-embed", embed_dim=_DIM, indexer=indexer,
                          indexing_service=IndexingService(),
                          get_vector_store=lambda fid, tok, folder=None: store,
                          invalidate_query_engine_cache=lambda fid: None)
    table = vsm.physical_table_name(folder.id, folder.vector_table_uuid)
    seg = patch("src.domain.rag.text_segmenter.get_segmenter", return_value=_Seg())
    seg.start()
    yield SimpleNamespace(folder=folder, fid=str(file_row.id), store=store, indexer=indexer,
                          svc=ChunkEditService(ctx), table=table)
    seg.stop()
    from db.db import get_engine
    with get_engine().begin() as conn:  # other tests count the vector tables in this database
        conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))


def _doc(fid):
    return Document(text=_DOC, metadata={"file_id": fid, "file_name": "field-notes.md"})


def _rows(table, where="", params=None):
    from db.db import get_engine
    with get_engine().connect() as conn:
        return conn.execute(text(f'SELECT node_id, text, metadata_, embedding::text FROM "{table}" {where}'),
                            params or {}).fetchall()


async def _bm25(env, word):
    from src.domain.rag.hybrid_search import HybridSearcher, SearchSettings
    s = HybridSearcher(SimpleNamespace(table_name=env.table), index=SimpleNamespace())
    s.folder_segmenter = AsyncMock(return_value=None)
    eng = _async_engine()
    with patch("db.db.get_async_engine", return_value=eng):
        out = await s.sparse(word, 10, SearchSettings(text_search_config="simple"))
    await eng.dispose()
    return [n.node.node_id for n in out]


async def _dense(env, vector):
    from src.domain.rag.hybrid_search import HybridSearcher
    s = HybridSearcher(SimpleNamespace(table_name=env.table), index=SimpleNamespace())
    eng = _async_engine()
    with patch("src.domain.rag.hybrid_search.HybridSearcher._dense_engine", return_value=eng):
        out = await s.dense("q", 3, query_embedding=vector)
    await eng.dispose()
    return [(n.node.node_id, round(n.score, 6)) for n in out]


def _leaf_with(env, word):
    rows = _rows(env.table, "WHERE metadata_->>'node_role' = 'leaf'")
    return next(r for r in rows if word in r[1])


async def test_edit_is_searchable_at_once_and_the_old_text_is_not(env):
    await env.indexer.index_document(_doc(env.fid), env.store)
    leaf = _leaf_with(env, "pelican")
    untouched = {r[0]: r for r in _rows(env.table) if r[0] != leaf[0] and r[2].get("node_role") == "leaf"}
    assert await _bm25(env, "pelican") == [leaf[0]]
    assert await _bm25(env, "quokka") == []

    out = await env.svc.edit_chunk(folder=env.folder, file_id=env.fid, node_id=leaf[0],
                                   text="The quokka colony nests on the north shore.",
                                   context="Field notes about quokkas.", editor="owner-a")

    assert await _bm25(env, "quokka") == [leaf[0]]
    assert await _bm25(env, "pelican") == []
    [(nid, txt, meta, emb)] = _rows(env.table, "WHERE node_id = :n", {"n": leaf[0]})
    assert txt == "The quokka colony nests on the north shore."
    assert meta["context_prefix"] == "Field notes about quokkas." and meta["edited_by"] == "owner-a"
    assert meta["edited_at"] == out["edited_at"] and "chunk_hash" not in meta
    retrieval = f"Field notes about quokkas.\n{meta['breadcrumb']}\n{txt}"
    expected = FakeEmbed.one(retrieval)
    assert [round(float(x), 5) for x in emb.strip("[]").split(",")] == [round(x, 5) for x in expected]
    assert (await _dense(env, expected))[0] == (leaf[0], 1.0)    # the vector search finds it first
    for nid, row in untouched.items():                           # nothing else changed
        assert _rows(env.table, "WHERE node_id = :n", {"n": nid})[0] == row


async def test_parent_holds_the_edited_text(env):
    from src.domain.rag.chunk_lookup import ChunkLookup
    await env.indexer.index_document(_doc(env.fid), env.store)
    leaf = _leaf_with(env, "giraffe")
    await env.svc.edit_chunk(folder=env.folder, file_id=env.fid, node_id=leaf[0],
                             text="The okapi herd crosses the river at dawn.", context="", editor=None)
    parent_id = leaf[2]["parent_node_id"]
    [(_, ptext, pmeta, _)] = _rows(env.table, "WHERE node_id = :n", {"n": parent_id})
    children = {r[0]: r[1] for r in _rows(env.table, "WHERE metadata_->>'node_role' = 'leaf'")}
    assert ptext == "\n\n".join(children[c] for c in pmeta["children_node_ids"])
    assert "okapi" in ptext and "giraffe" not in ptext
    eng = _async_engine()
    with patch("db.db.get_async_engine", return_value=eng):  # what auto-merge reads
        fetched = await ChunkLookup.afetch_nodes(env.store, [parent_id])
    await eng.dispose()
    assert fetched[parent_id].text == ptext


async def test_edits_are_counted_and_a_reindex_replaces_them(env):
    from db.db import get_engine
    from src.domain.rag.chunk_edit import edited_counts
    result = await env.indexer.index_document(_doc(env.fid), env.store)
    assert result["edited_replaced"] == 0
    leaf = _leaf_with(env, "pelican")
    await env.svc.edit_chunk(folder=env.folder, file_id=env.fid, node_id=leaf[0],
                             text="The quokka colony.", context="", editor="owner-a")
    assert edited_counts(get_engine(), env.table) == {env.fid: 1}

    again = await env.indexer.index_document(_doc(env.fid), env.store)
    assert again["edited_replaced"] == 1
    assert edited_counts(get_engine(), env.table) == {}
    assert "pelican" in _rows(env.table, "WHERE node_id = :n", {"n": leaf[0]})[0][1]
    assert await _bm25(env, "quokka") == []


async def test_edited_counts_of_a_folder_never_indexed(itest_db):
    from db.db import get_engine
    from src.domain.rag.chunk_edit import edited_counts
    assert edited_counts(get_engine(), "data_0_does_not_exist") == {}


async def test_edit_with_another_model_configured_is_refused(env):
    from src.domain.rag.chunk_edit import ChunkEditError
    await env.indexer.index_document(_doc(env.fid), env.store)
    leaf = _leaf_with(env, "pelican")
    env.svc._ctx.model_name = "another-model"
    with pytest.raises(ChunkEditError) as e:
        await env.svc.edit_chunk(folder=env.folder, file_id=env.fid, node_id=leaf[0],
                                 text="The quokka colony.", context="", editor=None)
    assert e.value.code == "embedding_model_changed"
    assert _rows(env.table, "WHERE node_id = :n", {"n": leaf[0]})[0] == leaf
