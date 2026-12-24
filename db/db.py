
from sqlalchemy import create_engine, Column, Integer, String, DateTime, ForeignKey, Text, BigInteger, Index, Boolean, Float, JSON
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PostgresUUID
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.sql import func
import uuid

from src.config.config_manager import Config
from src.utils.db_url import resolve_db_url

# Lazy init: do not create the engine at import time, so the application can load
# configuration (Config.set_config) before any DB connection is attempted.
_engine = None
Session = sessionmaker()
Base = declarative_base()


class Folder(Base):
    """Folder model."""
    __tablename__ = 'Folders'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    file_count = Column(Integer, default=0)
    total_size = Column(BigInteger, default=0)
    # user_token stores the owner key of this folder, used for authorization filtering:
    # "sub:<sub>" — the person the creating token belongs to (src/auth/owner_key.py) —,
    # "console" in open mode, or, for folders not yet claimed, the creating token's jti
    # (the pre-1.4.1 per-token key; src/adapter/folder_claim.py). Not a FK: users and
    # tokens live in MCP Gate, not here.
    user_token = Column(String(256), nullable=True)
    vector_table_uuid = Column(PostgresUUID(as_uuid=True), default=uuid.uuid4, nullable=False, unique=True)
    
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())


    def __repr__(self):
        return f"<Folder(id={self.id}, name='{self.name}')>"


class File(Base):
    """Database model for file records."""
    __tablename__ = 'Files'

    id = Column(PostgresUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    folder_id = Column(Integer, ForeignKey('Folders.id'), nullable=False)
    file_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size = Column(BigInteger, nullable=False)
    mime_type = Column(String(100))
    description = Column(Text)
    # Display spellings, normalised on write (src/domain/rag/doc_meta.py) and matched
    # case-insensitively. Rows uploaded before 1.6 may hold JSON null: read as no tags.
    tags = Column(JSONB, nullable=False, default=list, server_default='[]')
    # Flat {key: string | number | boolean | "YYYY-MM-DD"} (doc_meta.normalize_metadata).
    # The attribute cannot be called ``metadata`` (SQLAlchemy's declarative base uses it).
    doc_metadata = Column("metadata", JSONB, nullable=False, default=dict, server_default='{}')
    # sha256 computed at upload; compared against FileIndex.content_hash at index time to skip re-embedding when unchanged
    content_hash = Column(String(64), nullable=True)
    # The folder source (#21) that created this file; NULL for an upload. A sync only
    # ever rewrites or deletes files whose source_id is its own. Removing the source
    # keeps its files and sets this back to NULL (ON DELETE SET NULL).
    source_id = Column(Integer, ForeignKey('FolderSources.id', ondelete='SET NULL'), nullable=True)
    upload_time = Column(DateTime, default=func.now())
    updated_time = Column(DateTime, default=func.now(), onupdate=func.now())


    __table_args__ = (
        Index('idx_files_folder_id', 'folder_id'),
        Index('idx_files_upload_time', 'upload_time', postgresql_using='btree', postgresql_ops={'upload_time': 'DESC'}),
        Index('idx_files_folder_name', 'folder_id', 'file_name'),
        Index('idx_files_source_id', 'source_id'),
        Index('idx_files_tags_gin', 'tags', postgresql_using='gin',
              postgresql_ops={'tags': 'jsonb_path_ops'}),
        Index('idx_files_metadata_gin', 'metadata', postgresql_using='gin',
              postgresql_ops={'metadata': 'jsonb_path_ops'}),
    )

    def __repr__(self):
        return f"<FileRecord(id={self.id}, file_name='{self.file_name}', folder_id={self.folder_id}, size={self.file_size})>"


class FileIndex(Base):
    """Tracks which files have been indexed in LlamaIndex vector stores"""
    __tablename__ = 'FileIndices'

    id = Column(PostgresUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    file_id = Column(PostgresUUID(as_uuid=True), ForeignKey('Files.id'), nullable=False, unique=True)
    folder_id = Column(Integer, ForeignKey('Folders.id'), nullable=False)

    # LlamaIndex document ID (used to delete from vector store)
    index_id = Column(String(255), nullable=False)

    # Vector store table name (format: {folder_id}_{vector_table_uuid})
    vector_store_table = Column(String(255), nullable=True)

    chunk_size = Column(Integer, default=256)
    chunk_overlap = Column(Integer, default=50)
    # The application layer always passes a model name; NULL = unknown, never a fabricated legacy default
    embedding_model = Column(String(100), nullable=True)
    num_chunks = Column(Integer, default=0)

    status = Column(String(50), default="indexed")  # indexed, failed, deleted
    error_message = Column(Text, nullable=True)

    # Snapshot of File.content_hash at index time; a match lets a later reindex short-circuit
    content_hash = Column(String(64), nullable=True)

    # Indexed, but with a caveat the user should see (e.g. pages docling could not parse)
    index_warning = Column(Text, nullable=True)

    # Chunking pipeline that produced this file's chunks (chunk_identity.CHUNK_PIPELINE_VERSION);
    # NULL = indexed before versions were recorded
    pipeline_version = Column(String(16), nullable=True)

    # Vector length of the embedding model that indexed this file (rag.embedding.dimension);
    # NULL = indexed before it was recorded and not recoverable from the vector table
    embedding_dimension = Column(Integer, nullable=True)

    indexed_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())


    __table_args__ = (
        Index('idx_fileindices_folder_id', 'folder_id'),
        # No separate file_id index: unique=True above already creates one
        # (idx_fileindices_file_id was dropped as a duplicate, 20261103d0b001).
        Index('idx_fileindices_status', 'status'),
    )

    def __repr__(self):
        return f"<FileIndex(id={self.id}, file_id={self.file_id}, status='{self.status}')>"


class RuntimeSetting(Base):
    """Runtime setting overrides, layered on top of config/*.yaml at startup.

    key = dotted path (e.g. "rag.rerank.score_threshold"); value is JSONB wrapped as
    {"value": ...} because a bare scalar at the JSONB top level behaves inconsistently
    across drivers. config/*.yaml stays the factory default; this table holds live,
    individually resettable adjustments.
    """
    __tablename__ = 'RuntimeSettings'

    key = Column(String(255), primary_key=True)
    value = Column(JSONB, nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    updated_by = Column(String(64), nullable=True)  # masked token prefix, for audit


class SettingsAudit(Base):
    """Append-only audit log of setting changes (RuntimeSetting keeps only the current
    value); records who changed what, to what, and when."""
    __tablename__ = 'SettingsAudit'

    id = Column(Integer, primary_key=True, autoincrement=True)
    key = Column(String(255), nullable=False)
    action = Column(String(16), nullable=False)  # set / reset
    old_value = Column(JSONB, nullable=True)
    new_value = Column(JSONB, nullable=True)
    changed_by = Column(String(64), nullable=True)  # masked token / "console"
    changed_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (Index('idx_settings_audit_at', 'changed_at'),)


class IndexJob(Base):
    """Persistence for background index jobs. Written through by IndexingJobManager so
    job state survives restarts.

    Timestamps are ISO strings (matching IndexJobState serialization) to avoid timezone drift.
    """
    __tablename__ = 'IndexJobs'

    job_id = Column(PostgresUUID(as_uuid=True), primary_key=True)
    folder_id = Column(Integer, nullable=False)
    status = Column(String(32), nullable=False, default="pending")
    total_files = Column(Integer, default=0)
    processed_files = Column(Integer, default=0)
    current_index = Column(Integer, default=0)
    current_file_id = Column(String(255), nullable=True)
    current_file_name = Column(String(255), nullable=True)
    last_file_status = Column(String(64), nullable=True)
    last_message = Column(Text, nullable=True)
    message = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    skip_existing = Column(Boolean, default=True)
    started_at = Column(String(64), nullable=True)
    completed_at = Column(String(64), nullable=True)
    last_updated_at = Column(String(64), nullable=True)
    result_summary = Column(JSONB, nullable=True)
    scope_file_ids = Column(JSONB, nullable=False, default=list, server_default='[]')
    file_timings = Column(JSONB, nullable=False, default=list, server_default='[]')
    # "index" (parse + embed files) or a maintenance kind such as "rebuild_fts"
    kind = Column(String(32), nullable=False, default="index", server_default="index")

    __table_args__ = (
        Index('idx_indexjobs_folder_id', 'folder_id'),
        Index('idx_indexjobs_status', 'status'),
        Index('idx_indexjobs_last_updated', 'last_updated_at'),
    )

    def __repr__(self):
        return f"<IndexJob(job_id={self.job_id}, folder_id={self.folder_id}, status='{self.status}')>"


class QueryLog(Base):
    """Retrieval query log feeding analytics (volume / popular / zero-result / latency).

    One best-effort row per retrieval (a logging failure never blocks the query). Only a
    masked token prefix is kept, never the full token; operational telemetry, not
    authorization data.
    """
    __tablename__ = 'QueryLogs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    folder_id = Column(Integer, nullable=True)
    query = Column(Text, nullable=False)
    result_count = Column(Integer, default=0)
    latency_ms = Column(Integer, nullable=True)
    token_prefix = Column(String(64), nullable=True)  # masked prefix
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    # Best reranker score before the score threshold (None: no reranker / rerank failed).
    # Knowledge-gap analytics compare it with rag.rerank.gap_threshold.
    top_score = Column(Float, nullable=True)

    __table_args__ = (
        Index('idx_querylogs_folder', 'folder_id'),
        Index('idx_querylogs_created', 'created_at'),
    )


class AnswerFeedback(Base):
    """A thumbs up / down on an answer generated on the console's Search page (#20).

    One row per rated answer: ``answer_id`` is issued with the answer, and rating the
    same answer again (up → down, adding a reason) updates the row. The question, the
    answer text and the cited chunks are stored as the person saw them, so a rating
    still reads right after the documents change. Kept until the folder is deleted
    (the foreign key cascades); not pruned with the query logs.
    """
    __tablename__ = 'AnswerFeedback'

    id = Column(Integer, primary_key=True, autoincrement=True)
    folder_id = Column(Integer, ForeignKey('Folders.id', ondelete='CASCADE'), nullable=False)
    answer_id = Column(PostgresUUID(as_uuid=True), nullable=False)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    # [{"n": 1, "node_id": "…", "file_name": "…"}]: the [n] numbers shown in the answer
    # JSON on SQLite: the unit tests run this table on an in-memory SQLite database.
    citations = Column(JSONB().with_variant(JSON(), 'sqlite'), nullable=False, default=list,
                       server_default='[]')
    rating = Column(Integer, nullable=False)  # +1 up, -1 down
    # Thumbs down only: wrong_answer / missing_info / wrong_citation / other (NULL = not given)
    reason = Column(String(32), nullable=True)
    comment = Column(Text, nullable=True)
    # sub of the person who rated (NULL in open mode, where there is no person)
    rated_by = Column(String(256), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index('uq_answerfeedback_folder_answer', 'folder_id', 'answer_id', unique=True),
        Index('idx_answerfeedback_created', 'created_at'),
    )


class FolderSource(Base):
    """A place a folder's files are synced from (#21): a server directory for now.

    ``config`` holds the kind's settings, none of them secret (a directory source:
    ``{"path": ..., "include": [...], "exclude": [...]}``). The last run's outcome is
    kept here for the console; the run itself is an ``IndexJobs`` row of kind "sync".
    Goes with its folder (ON DELETE CASCADE).
    """
    __tablename__ = 'FolderSources'

    id = Column(Integer, primary_key=True, autoincrement=True)
    folder_id = Column(Integer, ForeignKey('Folders.id', ondelete='CASCADE'), nullable=False)
    kind = Column(String(32), nullable=False)
    config = Column(JSONB().with_variant(JSON(), 'sqlite'), nullable=False, default=dict,
                    server_default='{}')
    # sub (or API key name) of who added it: server directories are admin-only.
    created_by = Column(String(256), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    last_run_at = Column(DateTime(timezone=True), nullable=True)
    # succeeded / partial / failed / needs_confirmation (NULL = never run)
    last_status = Column(String(32), nullable=True)
    # {"job_id", "counts": {...}, "error", "pending_removal", "conflicts": [...]}
    last_result = Column(JSONB().with_variant(JSON(), 'sqlite'), nullable=True)

    __table_args__ = (Index('idx_foldersources_folder', 'folder_id'),)


class SourceItem(Base):
    """One item a source listed (a file's path relative to the directory), the file it
    became and the change token it had then. ``file_id`` is NULL while the item could
    not be added (a name already taken, a size or type refusal: ``last_error`` says
    which) and after the person deleted that file (it comes back on the next sync)."""
    __tablename__ = 'SourceItems'

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_id = Column(Integer, ForeignKey('FolderSources.id', ondelete='CASCADE'), nullable=False)
    item_key = Column(Text, nullable=False)
    file_id = Column(PostgresUUID(as_uuid=True), ForeignKey('Files.id', ondelete='SET NULL'),
                     nullable=True)
    # Change token from the listing (directory: "<mtime_ns>:<size>"); equal = not fetched.
    version = Column(String(255), nullable=True)
    # Complete listings in a row the item was absent from (pruned at the kind's threshold).
    miss_count = Column(Integer, nullable=False, default=0, server_default='0')
    last_error = Column(Text, nullable=True)

    __table_args__ = (
        Index('uq_sourceitems_source_key', 'source_id', 'item_key', unique=True),
        Index('idx_sourceitems_file_id', 'file_id'),
    )


def _int_or(value, default: int) -> int:
    # Config objects in tests are often MagicMocks; anything that is not a real int
    # falls back to the default rather than leaking a mock into create_engine.
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def pool_kwargs(db_conf, *, pool_size=None, max_overflow=None) -> dict:
    """QueuePool settings for an engine built from the ``database`` config section.

    Both shared engines (sync + async) take database.pool_size / max_overflow /
    pool_timeout / pool_recycle; pool_pre_ping drops connections the server closed
    (idle timeout, restart) instead of handing them to a request. ``pool_size`` /
    ``max_overflow`` override the configured values (the per-folder vector-store
    engines use a much smaller pool).
    """
    return {
        "pool_size": pool_size if pool_size is not None else _int_or(getattr(db_conf, "pool_size", None), 5),
        "max_overflow": max_overflow if max_overflow is not None else _int_or(getattr(db_conf, "max_overflow", None), 10),
        "pool_timeout": _int_or(getattr(db_conf, "pool_timeout", None), 30),
        "pool_recycle": _int_or(getattr(db_conf, "pool_recycle", None), 3600),
        "pool_pre_ping": True,
    }


def get_engine():
    """Return the configured SQLAlchemy engine, creating it from Config if not yet built.

    Note: Config.set_config(...) must be called before this function to load the configuration.
    """
    global _engine
    if _engine is None:
        # Read the database config from the Pydantic model; raise if the model isn't loaded
        db_conf = Config.get_database_config()
        if not db_conf:
            raise RuntimeError("Database configuration is missing in Pydantic ConfigModel.")
        db_uri = resolve_db_url(db_conf)
        # Default False: echo=True prints every SQL statement to the log — high volume
        # and possibly containing data values. Set echo: true in config to debug SQL.
        echo_flag = getattr(db_conf, 'echo', False)
        _engine = create_engine(
            db_uri,
            echo=echo_flag,
            **pool_kwargs(db_conf),
        )
        Session.configure(bind=_engine)
    return _engine


_async_engine = None


def existing_engine_pools() -> dict:
    """{"sync": pool, "async": pool} for the shared engines already created (never
    creates one; a scrape of /metrics must not open database connections)."""
    pools = {}
    if _engine is not None:
        pools["sync"] = _engine.pool
    if _async_engine is not None:
        pools["async"] = _async_engine.pool
    return pools


def get_async_engine():
    """Return the shared SQLAlchemy async engine (asyncpg driver), created lazily.

    Used on the query hot path for DB I/O that must not block the event loop. Reads the
    same config as get_engine() with the driver rewritten to postgresql+asyncpg://; its
    pool is counted independently from the sync engine. Every folder's PGVectorStore
    runs on this engine and get_engine() as well (see VectorStoreManager).
    """
    global _async_engine
    if _async_engine is None:
        from sqlalchemy.ext.asyncio import create_async_engine
        db_conf = Config.get_database_config()
        if not db_conf:
            raise RuntimeError("Database configuration is missing in Pydantic ConfigModel.")
        async_uri = resolve_db_url(db_conf).replace(
            "postgresql://", "postgresql+asyncpg://", 1)
        _async_engine = create_async_engine(
            async_uri,
            echo=getattr(db_conf, 'echo', False),
            **pool_kwargs(db_conf),
        )
    return _async_engine


def init_db(create_tables: bool = True):
    """Initialize the database connection, optionally creating tables.

    Args:
        create_tables: True → run Base.metadata.create_all (idempotent against an existing schema).

    Returns:
        The configured SQLAlchemy engine.
    """
    engine = get_engine()
    if create_tables:
        Base.metadata.create_all(engine)
    return engine
