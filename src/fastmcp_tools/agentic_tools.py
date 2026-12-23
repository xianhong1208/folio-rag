
"""Per-folder MCP tools — entry point.

config.modules.rag.mcp_tools.function_name points at this module's
register_agentic_tools. (The module and function names describe the agentic,
three-mode query and are referenced by existing config files, so they did
not change when the project was renamed to Folio.) It does two things:
1. Initializes DynamicToolManager (bound to the FastMCP instance).
2. Provides the _query function — injected as the backend when
   dynamic_tool_manager registers a tool.

When config.rag.retrieval.return_resource_files is True (default False) and
mode='search', the returned list appends the original file of the top-ranked hit
after the first JSON text block — one file, and only when it is no larger than
rag.retrieval.resource_file_max_bytes — so an MCP client (e.g. an agent builder)
can turn it into an artifact.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastmcp import FastMCP
from fastmcp.utilities.types import File
from mcp.types import Annotations, TextContent

from collections import Counter

from db.filedb import FileDB
from src import metrics
from src.adapter.rag import get_rag_adapter
from src.config.config_manager import Config
from src.domain.exceptions import (
    InvalidTokenError,
    UnauthorizedAccessError,
)
from src.fastmcp_tools.acl import extract_owner_key
from src.fastmcp_tools.dynamic_tool_manager import DynamicToolManager
from src.log import get_mcptools_logger, mask_token
from src.storage.file_storage import FileStorage


# Pretty-print summary box emitted at the end of each MCP tool call, gathering the
# key info (mode/folder/token, params, result stats, attachments, elapsed) in one place.

# Visual constants
_BOX_WIDTH = 90
_BOX_TOP = "═" * _BOX_WIDTH
_BOX_MID = "─" * _BOX_WIDTH
_MODE_ICONS = {"search": "🔍", "list": "📋", "read": "📖"}


def _truncate(s: str, max_len: int) -> str:
    """Truncate an over-long string and append an ellipsis."""
    if s is None:
        return ""
    s = str(s)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def _visual_width(s: str) -> int:
    """Estimate a string's terminal column width (CJK / fullwidth / emoji = 2, else 1)."""
    import unicodedata
    width = 0
    for ch in s:
        # East Asian Width property: W=Wide, F=Fullwidth -> 2 columns
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            width += 2
        # Emoji typically fall in 0x1F000-0x1FFFF / 0x2600-0x27FF / 0x1F900+
        elif 0x1F000 <= ord(ch) <= 0x1FFFF or 0x2600 <= ord(ch) <= 0x27FF:
            width += 2
        else:
            width += 1
    return width


def _center_line(text: str, width: int = _BOX_WIDTH) -> str:
    """Center text within width (accounting for CJK / emoji width)."""
    vw = _visual_width(text)
    if vw >= width:
        return text
    pad = (width - vw) // 2
    return " " * pad + text


def _format_summary_box(
    *,
    mode: str,
    folder_name: str,
    token: str,
    response: dict,
    attached_files: int,
    attached_bytes: int,
    elapsed_ms: float,
    error: Optional[str] = None,
) -> str:
    """Render the box summary for an entire tool call based on response."""
    icon = _MODE_ICONS.get(mode, "🔧")
    status_icon = "❌" if error else "✅"
    # Center the header content within _BOX_WIDTH (CJK/emoji widths included)
    header_inner = f"{icon}  {mode.upper()}   folder={folder_name}   token={mask_token(token)}"
    header = _center_line(header_inner)

    # Blank lines before and after the box to separate it from surrounding detail logs
    lines = ["", "", _BOX_TOP, header, _BOX_MID]

    # mode-specific body
    if mode == "search":
        lines.extend(_format_search_body(response))
    elif mode == "list":
        lines.extend(_format_list_body(response))
    elif mode == "read":
        lines.extend(_format_read_body(response))

    # attachment info
    if attached_files > 0:
        kb = attached_bytes / 1024
        lines.append(f"  Attach    : {attached_files} files (~{kb:.0f} KB)")

    # error / done
    lines.append(_BOX_MID)
    if error:
        lines.append(f"  {status_icon} FAIL    : {_truncate(error, 70)}   elapsed={elapsed_ms:.0f}ms")
    else:
        blocks_count = 1 + attached_files  # 1 text + N files
        block_breakdown = f"{blocks_count} blocks (1 text + {attached_files} files)" if attached_files else "1 text block"
        lines.append(f"  {status_icon} DONE    : {block_breakdown}   elapsed={elapsed_ms:.0f}ms")
    lines.append(_BOX_TOP)
    lines.append("")

    return "\n".join(lines)


def _json_block(payload: dict) -> TextContent:
    """The tool's JSON payload as an explicit MCP text block.

    FastMCP serialises a returned list that holds only plain strings as ONE JSON
    array, so a bare ``[json.dumps(...)]`` reached clients double-encoded
    (``["{\\"mode\\": …}"]``) whenever no file was attached. An explicit TextContent
    is passed through as is, with or without RagFile blocks after it.
    """
    return TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))


def _format_search_body(response: dict) -> List[str]:
    """search mode body: query / params / results distribution / files / scores / hint."""
    lines = []
    query = response.get("query", "")
    lines.append(f"  Query     : \"{_truncate(query, 70)}\"")

    # Infer params from the response (handle_search does not echo them explicitly,
    # but they are present in the results)
    results = response.get("results", []) or []
    total = response.get("total_results", 0)

    lines.append(f"  Results   : {total}")
    if results:
        # role distribution
        roles = Counter(r.get("node_role", "?") for r in results)
        merged_total = sum(
            r.get("merged_from_leaves", 0) for r in results if r.get("node_role") == "parent"
        )
        role_parts = []
        if roles.get("leaf"):
            role_parts.append(f"leaf:{roles['leaf']}")
        if roles.get("parent"):
            role_parts.append(f"parent:{roles['parent']}(+{merged_total} merged)")
        if roles.get("expanded"):
            role_parts.append(f"expanded:{roles['expanded']}")
        lines.append(f"    Roles   : {'  '.join(role_parts)}")

        # file distribution
        files = Counter(r.get("file_name", "?") for r in results)
        files_str = ", ".join(f"{name}:{cnt}" for name, cnt in files.most_common(3))
        if len(files) > 3:
            files_str += f", +{len(files) - 3} more"
        lines.append(f"    Files   : {_truncate(files_str, 70)}")

        # score distribution
        scores = [r.get("score", 0) for r in results]
        if scores:
            lines.append(
                f"    Scores  : min={min(scores):.3f}  max={max(scores):.3f}  avg={sum(scores)/len(scores):.3f}"
            )

    hint = response.get("_hint", "")
    if hint:
        # _hint can be long; truncate it
        lines.append(f"  Hint      : {_truncate(hint, 70)}")

    return lines


def _format_list_body(response: dict) -> List[str]:
    """list mode body: file count / index status distribution."""
    lines = []
    files = response.get("files", []) or []
    total = response.get("total_files", 0)

    lines.append(f"  Files     : {total}")

    if files:
        status_counts = Counter(f.get("indexed_status", "?") for f in files)
        status_parts = [f"{k}:{v}" for k, v in status_counts.most_common()]
        lines.append(f"    Status  : {'  '.join(status_parts)}")

        total_chunks = sum(f.get("chunk_count", 0) for f in files)
        lines.append(f"    Chunks  : {total_chunks} (total across all files)")

    return lines


def _format_read_body(response: dict) -> List[str]:
    """read mode body: file name / chunks / tokens / truncated."""
    lines = []
    file_name = response.get("file_name", "")
    file_id = response.get("file_id", "")
    chunk_count = response.get("chunk_count", 0)
    tokens = response.get("tokens_estimated", 0)
    truncated = response.get("truncated", False)

    lines.append(f"  File      : {_truncate(file_name, 60)}")
    lines.append(f"  File ID   : {file_id}")
    lines.append(f"  Loaded    : {chunk_count} chunks  ~{tokens} tokens"
                 + ("  ⚠️ TRUNCATED" if truncated else ""))
    return lines

logger = get_mcptools_logger()


# Extension -> standard MIME type mapping (aligned with the coreagent convention).
# Maintained here because Python's mimetypes.guess_type is imprecise for OOXML types
# such as .docx / .xlsx, returning 'application/octet-stream' which the artifacts UI
# cannot recognize. These are the IANA standard values.
_EXT_TO_MIME: Dict[str, str] = {
    "pdf":  "application/pdf",
    "doc":  "application/msword",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xls":  "application/vnd.ms-excel",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "csv":  "text/csv",
    "ppt":  "application/vnd.ms-powerpoint",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "txt":  "text/plain",
    "md":   "text/markdown",
    "rtf":  "application/rtf",
    "json": "application/json",
    "html": "text/html",
    "png":  "image/png",
    "jpg":  "image/jpeg",
    "jpeg": "image/jpeg",
    "tiff": "image/tiff",
    "tif":  "image/tiff",
    "webp": "image/webp",
    "gif":  "image/gif",
    "wav":  "audio/wav",
    "mp3":  "audio/mpeg",
}


class RagFile(File):
    """File subclass: keeps a clean extension in the URI but forces mimeType to the
    IANA standard value.

    FastMCP's File derives both the URI extension and the MIME type from format,
    so format='docx' yields mime='application/docx' (not the standard OOXML mime).
    This subclass keeps the URI's format-derived extension but replaces mimeType
    with the standard value at response time, so client-side artifacts can
    correctly identify the file format.
    """

    def __init__(
        self,
        data: bytes,
        format: str,
        name: str,
        mime_type: Optional[str] = None,
        annotations: Optional[Annotations] = None,
    ):
        super().__init__(data=data, format=format, name=name, annotations=annotations)
        self._standard_mime_type = mime_type

    def to_resource_content(self, mime_type=None, annotations=None):
        # The SDK's resource-content models are immutable (``mimeType`` is a
        # read-only alias property), so the standard type has to be passed in
        # when FastMCP builds the object rather than patched on afterwards. It
        # also lets FastMCP pick the right container: text/* becomes
        # TextResourceContents, everything else a base64 BlobResourceContents.
        return super().to_resource_content(
            mime_type=mime_type or self._standard_mime_type,
            annotations=annotations,
        )


def _build_resource_files(response: dict, max_bytes: Optional[int] = None) -> List[File]:
    """The original file of the top-ranked hit, as a RagFile (at most one file).

    Attaching every hit file used to add tens of thousands of tokens to a search
    response; the agent rarely needs more than the best source. A file larger
    than ``max_bytes`` (None = no cap) is not attached.

    Args:
        response: The dict produced by handle_search; results[] best first, each
            with file_id/file_name.
        max_bytes: Size cap for the attached file.

    Returns:
        ``[RagFile]`` or ``[]``.
    """
    results = response.get("results", []) if isinstance(response, dict) else []
    fid = next((r.get("file_id") for r in results if r.get("file_id")), None)
    if not fid:
        return []

    record = FileDB.get_by_ids([fid]).get(fid)
    if not record:
        logger.warning(f"File record missing for id={fid}, skipping artifact")
        return []
    size = getattr(record, "file_size", None)
    if max_bytes is not None and isinstance(size, int) and size > max_bytes:
        logger.info(f"Not attaching {record.file_name}: {size} bytes > cap {max_bytes}")
        return []
    try:
        file_bytes = FileStorage.read_file(record.file_path)
    except Exception as e:
        logger.warning(f"Failed to read file {record.file_name} (id={fid}): {e}")
        return []
    if max_bytes is not None and len(file_bytes) > max_bytes:
        logger.info(f"Not attaching {record.file_name}: {len(file_bytes)} bytes > cap {max_bytes}")
        return []
    p = Path(record.file_name)
    ext = p.suffix.lstrip('.').lower()
    logger.debug(f"Attached artifact: {record.file_name} ({len(file_bytes)} bytes, ext={ext})")
    return [RagFile(
        data=file_bytes,
        format=ext or "bin",
        name=p.stem,
        mime_type=_EXT_TO_MIME.get(ext),
    )]


def _retrieval_config():
    rag = getattr(Config.get_config_model(), "rag", None)
    return getattr(rag, "retrieval", None) if rag is not None else None


def resolve_search_defaults(top_k: Optional[int], expand_context: Optional[bool]):
    """Fill in omitted search knobs from the live config (runtime setting changes
    apply to the next call), then bound top_k to 1..MAX_TOP_K."""
    from src.domain.rag.agentic_handlers import clamp_top_k

    retrieval = None
    try:
        retrieval = _retrieval_config()
    except Exception:  # noqa: BLE001
        pass
    if top_k is None:
        top_k = getattr(retrieval, "default_top_k", None) or 5
    if expand_context is None:
        value = getattr(retrieval, "expand_context_default", True)
        expand_context = True if value is None else bool(value)
    return clamp_top_k(top_k), expand_context


def register_agentic_tools(mcp: FastMCP) -> None:
    """Module entry point — called by app.create_app after dynamic loading."""
    DynamicToolManager.initialize(mcp)
    # The person-wide folio_find (one static tool; scoped per caller at call time).
    from src.fastmcp_tools.find_tool import register_find_tool
    register_find_tool(mcp)
    logger.info("✅ Folio MCP tools module initialized")


async def _query(
    *,
    folder_name: str,
    mode: str,
    query: str,
    file_id: Optional[str],
    top_k: Optional[int],
    similarity_cutoff: Optional[float],
    expand_context: Optional[bool],
    offset: Optional[int] = None,
    file_ids: Optional[List[str]] = None,
    filters: Optional[dict] = None,
    rewrite: Optional[bool] = None,
) -> list:
    """Shared backend query for all per-folder MCP tools.

    Emits a multi-line box summary at the end of each call; detailed logs live in
    the domain layer's agentic_handlers.py.

    Args:
        folder_name: The target RAG folder.
        mode: One of ``search`` / ``list`` / ``read``.
        query: Query string (may be empty for mode=list).
        file_id: Required for mode=read; ignored for other modes.
        top_k: Return the top K results (None = rag.retrieval.default_top_k; 1..20).
        similarity_cutoff: Deprecated, accepted and ignored (no effect on rank
            fusion / rerank scores).
        expand_context: True -> for mode=search, unmerged leaves expand their
            neighbors (None = rag.retrieval.expand_context_default).
        offset: mode=read page start (chunk index).
        file_ids: mode=search: only these documents of the folder (ids from
            folio_find or mode=list); ids of other folders are ignored.
        filters: mode=search: only documents matching this document filter.
        rewrite: mode=search: rewrite the question when the first search is weak
            (None = rag.retrieval.query_rewrite.enabled).

    Returns:
        ``list[TextContent | RagFile]`` — the first element is the JSON payload
        (metadata + hits) as a text block; subsequent elements are RagFile objects (only for mode=search with
        return_resource_files enabled in config).
    """
    start = time.perf_counter()
    token: Optional[str] = None
    response: dict = {}
    attached_files = 0
    attached_bytes = 0
    error_msg: Optional[str] = None

    try:
        token = await extract_owner_key()
        top_k, expand_context = resolve_search_defaults(top_k, expand_context)
        adapter = get_rag_adapter()
        response = await adapter.query(
            folder_name=folder_name,
            mode=mode,
            query=query,
            file_id=file_id,
            top_k=top_k,
            similarity_cutoff=similarity_cutoff,
            expand_context=expand_context,
            token=token,
            offset=offset,
            file_ids=file_ids,
            filters=filters,
            **({"rewrite": rewrite} if rewrite is not None else {}),
        )

        content_blocks: list = [_json_block(response)]

        # Only search mode attaches artifacts (list/read do not need them)
        if mode == "search":
            retrieval = _retrieval_config()
            if retrieval is not None and getattr(retrieval, "return_resource_files", False):
                cap = getattr(retrieval, "resource_file_max_bytes", None)
                resource_files = await asyncio.to_thread(
                    _build_resource_files, response, cap if isinstance(cap, int) else None)
                content_blocks.extend(resource_files)
                attached_files = len(resource_files)
                attached_bytes = sum(len(f.data) for f in resource_files if hasattr(f, "data"))

        elapsed_ms = (time.perf_counter() - start) * 1000
        metrics.observe_mcp_call(
            mode, "invalid_request" if isinstance(response, dict) and response.get("error") else "ok",
            elapsed_ms / 1000)

        # Box summary for this tool call
        logger.info(_format_summary_box(
            mode=mode,
            folder_name=folder_name,
            token=token or "",
            response=response,
            attached_files=attached_files,
            attached_bytes=attached_bytes,
            elapsed_ms=elapsed_ms,
        ))

        return content_blocks

    except InvalidTokenError as exc:
        error_msg = f"AUTH_FAIL: {exc}"
        elapsed_ms = (time.perf_counter() - start) * 1000
        metrics.observe_mcp_call(mode, "unauthorized", elapsed_ms / 1000)
        # Still show the box when there is no token, but mark it as an error
        logger.warning(_format_summary_box(
            mode=mode, folder_name=folder_name, token=token or "(missing)",
            response={}, attached_files=0, attached_bytes=0,
            elapsed_ms=elapsed_ms, error=error_msg,
        ))
        return [_json_block({"error": "unauthorized", "detail": str(exc)})]

    except UnauthorizedAccessError as exc:
        error_msg = f"ACL_DENY: {exc}"
        elapsed_ms = (time.perf_counter() - start) * 1000
        metrics.observe_mcp_call(mode, "forbidden", elapsed_ms / 1000)
        logger.warning(_format_summary_box(
            mode=mode, folder_name=folder_name, token=token or "",
            response={}, attached_files=0, attached_bytes=0,
            elapsed_ms=elapsed_ms, error=error_msg,
        ))
        return [_json_block({"error": "forbidden", "detail": str(exc)})]

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - start) * 1000
        metrics.observe_mcp_call(mode, "error", elapsed_ms / 1000)
        logger.error(_format_summary_box(
            mode=mode, folder_name=folder_name, token=token or "",
            response={}, attached_files=0, attached_bytes=0,
            elapsed_ms=elapsed_ms, error=error_msg,
        ))
        logger.error("Tool exception traceback:", exc_info=True)
        return [_json_block({"error": "internal_error", "detail": f"Query failed: {exc}"})]


def register_folder_tool(folder_name: str, folder_description: Optional[str], user_token: str) -> bool:
    """Public API — called once per (token, folder) at app.py startup."""
    manager = DynamicToolManager.get_instance()
    return manager.register_folder_tool(
        folder_name=folder_name,
        query_function=_query,
        folder_description=folder_description,
        user_token=user_token,
    )


def unregister_folder_tool(folder_name: str, user_token: str) -> None:
    """Public API — called when a folder is deleted."""
    manager = DynamicToolManager.get_instance()
    manager.unregister_folder_tool(folder_name, user_token)
