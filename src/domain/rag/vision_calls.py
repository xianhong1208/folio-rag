"""Shared by the vision model's two callers, page transcription (cloud_parser) and figure
descriptions (figures): image encoding, the process-wide request limit and error classes."""

from __future__ import annotations

import io
import threading
from typing import Dict

# 401 / 403 / 404: every request would fail the same way.
FATAL_STATUS = {401, 403, 404}
MAX_IMAGE_SIDE = 2048


def png(img) -> bytes:
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


_slots_lock = threading.Lock()
_slots: Dict[int, threading.BoundedSemaphore] = {}


def global_slots(n: int) -> threading.BoundedSemaphore:
    """Process-wide limit on vision requests in flight (shared by all files)."""
    with _slots_lock:
        if n not in _slots:
            _slots.clear()  # a changed setting replaces the limiter for new requests
            _slots[n] = threading.BoundedSemaphore(n)
        return _slots[n]


def is_transport_error(exc: BaseException) -> bool:
    import httpx
    import openai  # core dependency (llm_client)
    return isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError,
                            httpx.TimeoutException, httpx.TransportError))
