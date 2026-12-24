
"""Dynamic Tool Manager — registers a single tool per folder accessible to a token.

The tool carries a mode parameter (search/list/read) plus expand_context.
"""

import hashlib
import re
import unicodedata
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional

from fastmcp import FastMCP
from pydantic import Field

from src.config.config_manager import Config
from src.log import get_mcptools_logger, mask_token
from db.folderdb import FolderDB

logger = get_mcptools_logger()

# MCP clients (Claude, OpenAI) accept tool names matching ^[a-zA-Z0-9_-]{1,64}$ only;
# one invalid name can make a client reject the whole tool list.
_TOOL_NAME_MAX = 64
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")


def _slug(text: str) -> str:
    """ASCII-only, underscore-joined form (accents stripped; CJK and symbols dropped)."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return _UNSAFE.sub("_", ascii_text).strip("_")


DEFAULT_TOOL_PREFIX = "Folio"

# Mirrors agentic_handlers.MAX_TOP_K (the MCP search cap, same as the REST API's).
MAX_TOP_K = 20

# Parameters the tool still accepts but no longer advertises. similarity_cutoff
# had no effect on rank-fusion / reranked scores; older clients that send it must
# not get a validation error, so it stays in the signature and is ignored.
HIDDEN_PARAMETERS = ("similarity_cutoff",)


def _make_tool_func(folder_name: str, query_function: Callable):
    """The per-folder tool. Every optional search knob defaults to None, which the
    backend resolves from the live config at call time."""

    async def folder_tool(
        query: Annotated[str, Field(description="Natural-language question (mode=search)")] = "",
        mode: Literal["search", "list", "read"] = "search",
        file_id: Annotated[Optional[str], Field(
            description="File to read (mode=read), from list or search results")] = None,
        top_k: Annotated[Optional[int], Field(
            description=f"mode=search: number of results, 1-{MAX_TOP_K} "
                        "(default: server setting)")] = None,
        expand_context: Annotated[Optional[bool], Field(
            description="mode=search: add neighbouring chunks of the same section "
                        "(default: server setting)")] = None,
        offset: Annotated[Optional[int], Field(
            description="mode=read: chunk index to start from; pass the previous "
                        "page's next_offset")] = None,
        file_ids: Annotated[Optional[List[str]], Field(
            description="mode=search: search only these documents (file_id values from "
                        "folio_find or mode=list)")] = None,
        filters: Annotated[Optional[Dict[str, Any]], Field(
            description="mode=search: search only documents matching this filter "
                        "(same object as folio_find's filters)")] = None,
        rewrite: Annotated[Optional[bool], Field(
            description="mode=search: when the first search is weak, let the server rewrite "
                        "the question and search again (default: server setting; false if "
                        "you rephrase queries yourself)")] = None,
        similarity_cutoff: Optional[float] = None,
    ) -> list:
        extra = {}
        # Passed only when given, so a backend written before 1.6 keeps working.
        if file_ids is not None:
            extra["file_ids"] = file_ids
        if filters is not None:
            extra["filters"] = filters
        if rewrite is not None:
            extra["rewrite"] = rewrite
        return await query_function(
            folder_name=folder_name,
            mode=mode,
            query=query,
            file_id=file_id,
            top_k=top_k,
            similarity_cutoff=similarity_cutoff,
            expand_context=expand_context,
            offset=offset,
            **extra,
        )

    return folder_tool


def _hide_parameters(tool, names):
    """A copy of ``tool`` whose advertised input schema omits ``names``.

    Arguments are validated against the function signature, not this schema, so
    a client that still sends a hidden parameter is accepted (and it is ignored).
    """
    params = dict(tool.parameters or {})
    props = {k: v for k, v in (params.get("properties") or {}).items() if k not in names}
    params["properties"] = props
    if "required" in params:
        params["required"] = [r for r in params["required"] if r not in names]
    return tool.model_copy(update={"parameters": params})


def configured_tool_prefix() -> str:
    """The client-safe tool prefix from ``app.tool_prefix`` (default ``Folio``)."""
    try:
        config = Config.get_config_model()
        prefix = getattr(getattr(config, "app", None), "tool_prefix", None)
    except Exception:
        prefix = None
    return _slug(prefix or "") or DEFAULT_TOOL_PREFIX


def tool_name_for(prefix: str, folder_name: str) -> str:
    """Deterministic, client-safe MCP tool name for a folder.

    ``<prefix>_<folder>`` when the folder name is already safe and short enough;
    otherwise ``<prefix>_<readable ascii part>_<8-hex sha1 of the real name>``. The hash
    keeps names distinct when the readable part collides (CJK names, "a b" vs "a_b",
    long names that only differ after the cut) and the name stable across restarts,
    so tokens with a same-named folder keep sharing one tool.
    """
    pre = _slug(prefix or "") or DEFAULT_TOOL_PREFIX
    plain = f"{pre}_{folder_name}"
    if _UNSAFE.search(folder_name) is None and folder_name and len(plain) <= _TOOL_NAME_MAX:
        return plain
    digest = hashlib.sha1(folder_name.encode("utf-8")).hexdigest()[:8]
    room = _TOOL_NAME_MAX - len(pre) - len(digest) - 2  # two underscores
    readable = _slug(folder_name)[:max(room, 0)].rstrip("_")
    name = f"{pre}_{readable}_{digest}" if readable else f"{pre}_{digest}"
    return name[:_TOOL_NAME_MAX]


def build_folder_tool(folder_name: str, tool_name: str, query_function: Callable):
    """The FastMCP tool of one folder, as registered.

    One tool serves every person who has a folder of this name, so it holds nothing of any one
    person: the folder's own description is added per caller when tools are listed
    (AuthFilteredFastMCP._apply_token_filter). Defaults are not baked in either: they are read
    from the live config on every call.
    """
    desc_parts = [
        f"**Search tool for the '{folder_name}' folder**",
        "",
    ]
    desc_parts.extend([
        "## Three modes (each has its own use; do not mix them up)",
        "",
        "### `mode=\"search\"` (default; the right choice almost every time)",
        "Natural-language retrieval. Hits are auto-merged with sibling chunks of the same",
        "section and expanded with neighbouring chunks of that section for context.",
        "**Use when**:",
        "- the user asks what something is, what a rule says, or whether X is mentioned",
        "- you need an answer, a lead or a passage from this folder",
        "- you do not know which file holds the answer",
        "",
        "### `mode=\"list\"` (table of contents)",
        "Lists every file with its file_id, estimated_tokens and indexed_status.",
        "**Use when**:",
        "- the user asks which files the folder contains",
        "- you need a file_id for a follow-up read (rare)",
        "- do NOT call it just to look around before searching — search directly",
        "",
        "### `mode=\"read\"` (whole file; use sparingly)",
        "Returns the text of one file, up to ~30000 tokens per call; a longer file comes",
        "in pages (the response's next_offset is the offset of the next page).",
        "**Only when**:",
        "- the user explicitly asks for the complete content, a transcript or the whole document",
        "- the user wants the whole file translated or summarised line by line",
        "- the file is an audio transcript and the user wants the full conversation",
        "",
        "**Never use read**:",
        "- to answer a specific question — use search",
        "- for vague \"tell me more about this file\" requests — search for what matters",
        "- because search results were weak — rephrase the query instead",
        "- to browse — use list",
        "",
        "**Why**: one read puts up to ~30000 tokens into your context, mostly unrelated to",
        "the question. search already merges and expands context and is usually enough.",
        "",
        "## Parameters",
        "- `query` (str): required for mode=search; ignored by list/read",
        "- `mode` (str): search / list / read, default search",
        "- `file_id` (str): required for mode=read (from list or search results)",
        f"- `top_k` (int, 1-{MAX_TOP_K}): mode=search, number of results; default: server setting",
        "- `expand_context` (bool): mode=search, add neighbouring chunks; default: server setting",
        "- `offset` (int): mode=read, chunk index to start from (next_offset of the previous page)",
        "- `file_ids` (list): mode=search, search only these documents of this folder (the",
        "  file_id values folio_find or mode=list returned; ids of other folders are ignored)",
        "- `filters` (object): mode=search, only documents matching this filter (tags,",
        "  metadata, file type, upload dates; the same object as folio_find's `filters`)",
        "- `rewrite` (bool): mode=search, when the first search is weak the server rewrites",
        "  the question and searches again; default: server setting. Pass false if you",
        "  rephrase queries yourself.",
        "",
        "To find documents across ALL folders first (by topic, tags or metadata), use",
        "folio_find, then search inside the ones it returns here with file_ids.",
        "",
        "Response: JSON with mode, results, score_type (what score means: rerank =",
        "relevance 0-1, rrf = rank fusion — compare scores only within one response),",
        "low_relevance (true = nothing here matches the question well: say the folder",
        "does not cover it rather than answering from weak passages) and _hint",
        "(suggested next step).",
    ])
    description = "\n".join(desc_parts)

    tool_func = _make_tool_func(folder_name, query_function)
    tool_func.__name__ = tool_name
    tool_func.__doc__ = f"Folio tool for folder '{folder_name}' (search / list / read modes)"

    from fastmcp.tools import Tool

    tool = Tool.from_function(
        tool_func, name=tool_name, description=description, output_schema=None)
    return _hide_parameters(tool, HIDDEN_PARAMETERS)


def describe_for_caller(description: str, folder_description: Optional[str]) -> str:
    """A folder tool's description as one caller sees it: their own description of the folder as
    "Folder purpose" under the title and as "Folder notes" at the end (the layout Folio has always
    listed). Applied per caller when tools are listed, never to the registered tool."""
    if not folder_description:
        return description
    title, sep, rest = description.partition("\n\n")
    body = f"{title}\n\nFolder purpose: {folder_description}\n\n{rest}" if sep else description
    return f"{body}\n\nFolder notes: {folder_description}"


# Stands in for the folder name in the folder-tool template (folder_tool_template).
FOLDER_PLACEHOLDER = "{folder}"


async def _template_query(**_kwargs):  # never called: the template is only hashed and listed
    return []


def folder_tool_template(prefix: Optional[str] = None):
    """The folder tool with the folder left out: what every ``<prefix>_<folder>`` tool is pinned as
    in MCP Gate (src/fastmcp_tools/tool_policy.py). Its name is ``<prefix>.folder``, which no folder
    tool can have (tool_name_for joins with "_" and never keeps a dot); the folder's own name and
    description are not part of it, so one approval covers every folder."""
    pre = _slug(prefix or "") or configured_tool_prefix()
    return build_folder_tool(FOLDER_PLACEHOLDER, folder_template_name(pre), _template_query)


def folder_template_name(prefix: Optional[str] = None) -> str:
    """``<prefix>.folder``: the name the folder tools share in MCP Gate (folder_tool_template)."""
    return f"{_slug(prefix or '') or configured_tool_prefix()}.folder"


class DynamicToolManager:
    """Singleton that manages per-folder MCP tool registration."""

    _instance: Optional["DynamicToolManager"] = None
    _mcp: Optional[FastMCP] = None
    _registered_tools: Dict[str, Callable] = {}                # tool_name -> func
    _token_folder_to_tool: Dict[str, str] = {}                 # "{token}:{folder}" -> tool_name
    _token_folder_descriptions: Dict[str, str] = {}            # "{token}:{folder}" -> description
    _tool_to_folder: Dict[str, str] = {}                       # tool_name -> folder name
    # Monotonic version — incremented on every register/unregister so external
    # caches (e.g., AuthFilteredFastMCP._filter_cache) can detect registry changes
    # without a separate invalidation channel.
    _registry_version: int = 0

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def initialize(cls, mcp: FastMCP):
        instance = cls()
        instance._mcp = mcp
        logger.info("DynamicToolManager initialized")
        return instance

    @classmethod
    def get_instance(cls) -> "DynamicToolManager":
        if cls._instance is None or cls._instance._mcp is None:
            raise RuntimeError("DynamicToolManager not initialized. Call initialize(mcp) first.")
        return cls._instance

    def get_registered_tools(self) -> Dict[str, Callable]:
        """Return the registry of dynamically registered per-folder tools.

        Used by AuthFilteredFastMCP to distinguish dynamic (folder-scoped) tools
        from static ones — name-prefix heuristics are unreliable when tool_prefix
        changes via config.
        """
        return self._registered_tools

    @classmethod
    def get_registry_version(cls) -> int:
        """Monotonic counter — bumped on every register/unregister.

        External caches keyed by token alone go stale when folders are added or
        removed for that token. Include this version in the cache key so cache
        entries auto-invalidate without an out-of-band purge call.
        """
        return cls._registry_version

    def register_folder_tool(
        self,
        folder_name: str,
        query_function: Callable,
        folder_description: Optional[str] = None,
        user_token: Optional[str] = None,
    ) -> bool:
        """Register a per-token, per-folder tool.

        Args:
            folder_name: Folder name.
            query_function: Async function with keyword arguments (folder_name, mode,
                query, file_id, top_k, similarity_cutoff, expand_context, offset);
                top_k / expand_context / offset arrive as None when the caller
                left them out.
            folder_description: This token's own description of the folder. It is kept per
                token and added to the description only in that token's tool list; the
                registered tool (shared by every token with a same-named folder) never
                carries it.
            user_token: Token (required) — used for ACL filtering (only this token
                can see the tool).

        Returns:
            True if registered (or already exists for this token).
        """
        if self._mcp is None:
            raise RuntimeError("FastMCP instance not set")
        if not user_token:
            logger.error("user_token is required")
            return False

        # ACL pre-check: confirm the token actually has access to this folder
        user_folders = FolderDB.get(user_token=user_token)
        if not any(f.name == folder_name for f in user_folders):
            logger.warning(
                f"Token {mask_token(user_token)} has no access to folder '{folder_name}', skip"
            )
            return False

        token_folder_key = f"{user_token}:{folder_name}"

        if folder_description:
            if self._token_folder_descriptions.get(token_folder_key) != folder_description:
                self._token_folder_descriptions[token_folder_key] = folder_description
                DynamicToolManager._registry_version += 1  # cached tool lists show the new text
        elif self._token_folder_descriptions.pop(token_folder_key, None) is not None:
            DynamicToolManager._registry_version += 1

        if token_folder_key in self._token_folder_to_tool:
            return True  # already registered

        # Tool name: config prefix (default Folio) + a client-safe form of the folder name
        tool_name = tool_name_for(configured_tool_prefix(), folder_name)

        # Tool name already registered by another token? Share the same tool function
        if tool_name in self._registered_tools:
            self._token_folder_to_tool[token_folder_key] = tool_name
            self._tool_to_folder[tool_name] = folder_name
            logger.info(
                f"Token {mask_token(user_token)} shares existing tool: {tool_name}"
            )
            return True

        tool = build_folder_tool(folder_name, tool_name, query_function)
        self._mcp.add_tool(tool)

        self._registered_tools[tool_name] = tool.fn  # the folder's tool function
        self._token_folder_to_tool[token_folder_key] = tool_name
        self._tool_to_folder[tool_name] = folder_name
        DynamicToolManager._registry_version += 1  # bust external caches

        logger.info(
            f"✅ Registered {tool_name} (token={mask_token(user_token)}, folder={folder_name})"
        )
        return True

    def unregister_folder_tool(self, folder_name: str, user_token: str):
        """Remove a user_token's access to a folder's tool.

        If that token is the last user, unregister the tool itself as well.

        Args:
            folder_name: Folder name (corresponding to a registered tool).
            user_token: The token to remove.
        """
        if self._mcp is None:
            raise RuntimeError("FastMCP instance not set")
        if not user_token:
            return

        token_folder_key = f"{user_token}:{folder_name}"
        tool_name = self._token_folder_to_tool.get(token_folder_key)
        if not tool_name:
            return

        self._token_folder_to_tool.pop(token_folder_key, None)
        self._token_folder_descriptions.pop(token_folder_key, None)
        DynamicToolManager._registry_version += 1  # bust external caches

        # Any other tokens still using it?
        still_in_use = any(
            t == tool_name for t in self._token_folder_to_tool.values()
        )
        if not still_in_use:
            try:
                # FastMCP v3: mcp.remove_tool() is deprecated; use local_provider instead
                if hasattr(self._mcp, "local_provider") and hasattr(
                    self._mcp.local_provider, "remove_tool"
                ):
                    self._mcp.local_provider.remove_tool(tool_name)
                else:
                    # Fallback: older FastMCP still uses the top-level API
                    self._mcp.remove_tool(tool_name)
            except Exception as e:
                logger.warning(f"Failed to remove tool {tool_name} from MCP: {e}")
            self._registered_tools.pop(tool_name, None)
            self._tool_to_folder.pop(tool_name, None)
            logger.info(f"Tool '{tool_name}' fully removed (no remaining users)")
        else:
            logger.info(f"Token {mask_token(user_token)} removed from '{tool_name}' (others still use it)")

    def get_tools_by_token(self, user_token: str) -> list[str]:
        return [
            tool_name
            for key, tool_name in self._token_folder_to_tool.items()
            if key.startswith(f"{user_token}:")
        ]

    def get_folder_description_for_token(
        self, folder_name: str, user_token: str
    ) -> Optional[str]:
        return self._token_folder_descriptions.get(f"{user_token}:{folder_name}")

    def get_folder_name_from_tool(self, tool_name: str) -> Optional[str]:
        """Folder name behind a registered tool (tool names are slugged, so this is a lookup)."""
        return self._tool_to_folder.get(tool_name)
