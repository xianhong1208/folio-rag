"""Text cleaning shared by every parse path and the parsed-document view (doc_view)."""

from __future__ import annotations

from src.domain.rag.han_script import strip_invisible


def clean_text(text: str) -> str:
    """Strip NUL and control characters (rejected by PostgreSQL; commonly sourced from PDF
    font tables / ICC profiles), zero-width characters (they split keyword tokens), and
    turn no-break / thin spaces into plain spaces."""
    if not text:
        return text
    cleaned = strip_invisible(text).replace('\x00', '')
    cleaned = ''.join(
        char for char in cleaned
        if char in ('\n', '\t', '\r') or ord(char) >= 32
    )
    return cleaned
