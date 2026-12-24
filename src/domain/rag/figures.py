"""Figures described by the vision model (#18).

Pages read by the vision model describe their figures inline (cloud_parser's page prompt).
This module covers the two paths where a figure is an embedded image the parser would
otherwise drop: PDFs read from their text layer (pdf_text_layer) and Office / OpenDocument
files read by docling (docling_loader). Each figure that is large enough gets one call to
``rag.parsing.vision`` and becomes a paragraph ``[Figure: <description>]``, chunked on its
own with content type ``picture`` (docling_loader._chunk_provenance), so it is searched and
cited like any passage.

- No vision model configured: nothing here runs; figures are skipped as before.
- Small images (icons, logos, bullets, rules) are skipped: see ``is_small``. An image whose
  pixels already appeared in the same file (a logo on every page) is described once.
- Usage: a described figure counts as one page against ``max_pages_per_day`` (the shared
  ``vision_pages`` budget) and against ``max_pages_per_file``, and the file may have at most ``max_figures_per_file`` described
  figures. A figure over a cap is left out, the file still indexes, and the file's warning
  says how many were left out and why.
- A figure the model cannot describe after retries is left out the same way (counted in the
  warning); a 401 / 403 / 404 or an untrusted certificate stops describing the file's other
  figures, since every call would fail the same way.
"""

from __future__ import annotations

import base64
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.log import get_api_logger
from src.domain.rag.usage_budget import BUDGET
from src.domain.rag.vision_calls import FATAL_STATUS
from src.utils.http_retry import RETRYABLE_STATUS, RetryPolicy, compute_delay
from src.utils.tls import is_certificate_error

logger = get_api_logger()

FIGURE_PREFIX = "[Figure: "

# An image is a figure worth a call when both its sides are at least MIN_SIDE_PX pixels,
# it has at least MIN_PIXELS pixels, and, when its place on the page is known, it covers at
# least MIN_PAGE_SHARE of the page. Icons and bullets fail the pixel test; logos are often
# stored at a high resolution but drawn small, so the page share catches them.
MIN_SIDE_PX = 64
MIN_PIXELS = 150 * 150
MIN_PAGE_SHARE = 0.03

FIGURE_PROMPT = """\
You describe ONE figure (a chart, diagram, table image, screenshot or photo) from a document,
so that the description can be found by search.

- Write 1 to 3 sentences, in the language you are asked to write in.
- Name what the figure is and its title. For a chart give the axis labels, the legend entries
  and the numbers it shows (the values of the bars, points or slices that are labelled or
  readable). For a diagram name its parts and how they connect. For a photo say what it shows.
- Copy numbers, names and labels exactly as they appear. Do not guess values that are not shown.
- Output only the description: no heading, no list, no code fences, no brackets."""



def is_small(width: int, height: int, page_share: Optional[float] = None) -> bool:
    """Whether an image is too small to be a figure (icon, logo, bullet, rule)."""
    if min(width, height) < MIN_SIDE_PX or width * height < MIN_PIXELS:
        return True
    return page_share is not None and page_share < MIN_PAGE_SHARE


def figure_text(description: str) -> str:
    """The paragraph a figure is indexed as."""
    return f"{FIGURE_PREFIX}{' '.join(description.split()).strip(' []')}]"


def is_figure_text(text: str) -> bool:
    t = (text or "").strip()
    return t.startswith(FIGURE_PREFIX) and t.endswith("]")


def png_bytes(image: Any) -> bytes:
    """A PIL image as PNG, longest side at most vision_calls.MAX_IMAGE_SIDE. Transparency is
    flattened onto white: dropped, the transparent parts of a PDF image come out black."""
    from PIL import Image
    from src.domain.rag.vision_calls import png
    if image.mode in ("RGBA", "LA", "P") and (image.mode != "P" or "transparency" in image.info):
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    return png(image.copy())


@dataclass
class Figure:
    """One image found in a document: ``key`` is the caller's handle (where to insert)."""
    key: Any
    png: bytes
    description: Optional[str] = None


@dataclass
class FigureStats:
    found: int = 0
    small: int = 0
    repeated: int = 0
    described: int = 0
    failed: int = 0
    over_cap: Dict[str, int] = field(default_factory=dict)  # cap name -> figures left out
    calls: int = 0

    def note(self) -> Optional[str]:
        """The file's warning for figures that were left out (None when none were)."""
        parts = []
        for cap, n in self.over_cap.items():
            parts.append(f"{n} figure(s) not described: {cap} reached")
        if self.failed:
            parts.append(f"{self.failed} figure(s) not described: the vision model failed on them")
        if not parts:
            return None
        return "; ".join(parts) + ". The rest of the file is indexed; re-index it to retry."


def add_note(warnings: Optional[dict], note: Optional[str]) -> None:
    """Append a figure note to the file's warning (keeping a page warning that is there)."""
    if warnings is None or not note:
        return
    prev = warnings.get("warning")
    warnings["warning"] = f"{prev} {note}" if prev else note


class FigureDescriber:
    """Describes a file's figures with ``rag.parsing.vision``, within the caps."""

    def __init__(self, parsing_cfg, *, client_factory: Optional[Callable] = None,
                 sleep: Callable[[float], Any] = time.sleep, budget=BUDGET):
        vision = parsing_cfg.vision
        self.cfg = parsing_cfg
        self.vision = vision
        self._sleep = sleep
        self._budget = budget
        self._policy = RetryPolicy(max_retries=vision.max_retries, backoff_base=2.0, backoff_max=60.0)
        self._client_factory = client_factory or self._default_client

    @classmethod
    def from_config(cls, rag_config) -> Optional["FigureDescriber"]:
        """A describer when a vision model is configured, else None (figures are skipped)."""
        from src.config.roles import vision_model
        if rag_config is None or vision_model(rag_config) is None:
            return None
        return cls(rag_config.parsing)

    def _default_client(self):
        from src.domain.rag.llm_client import create_openai_client
        return create_openai_client(self.vision.model_copy(update={"max_retries": 0}),
                                    metrics_role="vision")

    # -- admission -----------------------------------------------------------
    def admit(self, images: List[tuple]) -> tuple:
        """Choose the figures to describe from ``images`` = [(key, (width, height), page share
        or None, load), ...] in document order, ``load()`` returning the PIL image (called only
        for an image that is not small). Returns (figures, stats): small and repeated images
        are skipped, then each figure takes one page of the per-file and daily budgets and one
        slot of max_figures_per_file; the first figure that does not fit stops admission and
        it and every later figure count as over that cap."""
        stats = FigureStats(found=len(images))
        figures: List[Figure] = []
        seen = set()
        fig_cap = self.cfg.max_figures_per_file
        page_cap = self.cfg.max_pages_per_file
        stopped: Optional[str] = None
        for key, (w, h), share, load in images:
            if is_small(w, h, share):
                stats.small += 1
                continue
            try:
                png = png_bytes(load())
            except Exception as e:  # noqa: BLE001 - an image that cannot be decoded is skipped
                logger.warning(f"[FIGURES] an image could not be decoded ({type(e).__name__}); skipped")
                stats.found -= 1
                continue
            digest = hashlib.sha256(png).digest()
            if digest in seen:
                stats.repeated += 1
                continue
            seen.add(digest)
            if stopped is None:
                if fig_cap and len(figures) >= fig_cap:
                    stopped = f"rag.parsing.max_figures_per_file ({fig_cap})"
                elif page_cap and len(figures) >= page_cap:
                    stopped = f"rag.parsing.max_pages_per_file ({page_cap})"
                elif not self._budget.try_consume("vision_pages", 1, self.cfg.max_pages_per_day):
                    stopped = f"rag.parsing.max_pages_per_day ({self.cfg.max_pages_per_day})"
            if stopped is not None:
                stats.over_cap[stopped] = stats.over_cap.get(stopped, 0) + 1
                continue
            figures.append(Figure(key=key, png=png))
        return figures, stats

    # -- calls ---------------------------------------------------------------
    def _call(self, client, png: bytes, language: str) -> str:
        model = self.vision.azure_deployment or self.vision.model
        uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": FIGURE_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Describe this figure in {language}."},
                    {"type": "image_url", "image_url": {"url": uri}},
                ]},
            ],
            max_tokens=min(self.vision.max_tokens, 512),
            temperature=0,
        )
        return (resp.choices[0].message.content or "").strip()

    def _describe_one(self, client, fig: Figure, stop: dict, language: str) -> None:
        from src.domain.rag.vision_calls import global_slots, is_transport_error
        slots = global_slots(self.cfg.max_concurrency)
        for attempt in range(self._policy.max_retries + 1):
            if stop.get("reason"):
                return
            response = None
            try:
                with stop["lock"]:
                    stop["calls"] += 1
                with slots:
                    text = self._call(client, fig.png, language)
                if text:
                    fig.description = text
                    return
            except Exception as e:  # noqa: BLE001 - one figure never fails the file
                status = getattr(e, "status_code", None)
                response = getattr(e, "response", None)
                if status in FATAL_STATUS or is_certificate_error(e):
                    stop["reason"] = f"HTTP {status}" if status else "untrusted certificate"
                    return
                if not (status in RETRYABLE_STATUS or is_transport_error(e)):
                    return
            if attempt < self._policy.max_retries:
                self._sleep(compute_delay(self._policy, attempt, response))

    def describe(self, figures: List[Figure], stats: FigureStats, file_name: str,
                 document_text: str = "", progress_cb: Optional[Callable] = None) -> None:
        """Fill ``description`` on each figure the model describes; count the rest as failed.

        Descriptions are written in the document's language (han_script.document_language of
        ``document_text``; English for other scripts), the language the document is searched
        in: asked for "the language of the figure", the model wrote an English chart up in
        Chinese and a Chinese one in English. In a Traditional Chinese document, Simplified
        characters that slip into a description are converted (han_script.fix_simplified)."""
        if not figures:
            return
        from src.domain.rag.han_script import document_language, fix_simplified
        language = document_language(document_text) or "English"
        t0 = time.time()
        client = self._client_factory()
        stop: dict = {"calls": 0, "lock": threading.Lock(), "done": 0}

        def run(fig: Figure) -> None:
            self._describe_one(client, fig, stop, language)
            with stop["lock"]:
                stop["done"] += 1
                n = stop["done"]
            if progress_cb is not None:
                try:
                    progress_cb("loading", n, len(figures))
                except Exception:  # noqa: BLE001 - progress must never stop parsing
                    pass

        try:
            with ThreadPoolExecutor(max_workers=max(1, min(self.cfg.max_concurrency, len(figures)))) as pool:
                list(pool.map(run, figures))
        finally:
            close = getattr(client, "close", None)
            if close:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        for fig in figures:
            if fig.description:
                fig.description = fix_simplified(fig.description, document_text)
        stats.calls = stop["calls"]
        stats.described = sum(1 for f in figures if f.description)
        stats.failed = len(figures) - stats.described
        if stop.get("reason"):
            logger.warning(f"[FIGURES] {file_name}: the vision model refused a figure "
                           f"({stop['reason']}); the file's other figures were not sent")
        logger.info(f"[FIGURES] {file_name}: {stats.found} image(s): {stats.small} small, "
                    f"{stats.repeated} repeated, {stats.described} described, {stats.failed} failed, "
                    f"over a cap {sum(stats.over_cap.values())}; {stats.calls} call(s) "
                    f"in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------- docling documents

def _page_share(item: Any, doc: Any) -> Optional[float]:
    """Share of its page a docling picture covers, when both are known (pptx); else None."""
    try:
        prov = item.prov[0]
        page = doc.pages[prov.page_no]
        area = page.size.width * page.size.height
        if area <= 1:
            return None
        return abs(prov.bbox.width * prov.bbox.height) / area
    except Exception:  # noqa: BLE001 - unknown place: judged by pixels alone
        return None


def describe_docling_pictures(doc: Any, describer: Optional[FigureDescriber], file_name: str,
                              warnings: Optional[dict] = None,
                              progress_cb: Optional[Callable] = None) -> Optional[FigureStats]:
    """Give each picture of a docling document a ``[Figure: ...]`` caption (a text item under
    the picture, so it sits at the picture's place in reading order and carries its page).
    Without a describer nothing changes."""
    if describer is None:
        return None
    from docling_core.types.doc.labels import DocItemLabel

    images = []
    for pic in getattr(doc, "pictures", []) or []:
        try:
            image = pic.get_image(doc)
        except Exception:  # noqa: BLE001 - an image docling cannot decode is skipped
            image = None
        if image is None:
            continue
        images.append((pic, image.size, _page_share(pic, doc), lambda im=image: im))
    figures, stats = describer.admit(images)
    text = "\n".join(getattr(t, "text", "") or "" for t in getattr(doc, "texts", []) or [])
    describer.describe(figures, stats, file_name, document_text=text, progress_cb=progress_cb)
    for fig in figures:
        if not fig.description:
            continue
        pic = fig.key
        text = figure_text(fig.description)
        prov = pic.prov[0] if getattr(pic, "prov", None) else None
        if prov is not None:
            prov = prov.model_copy(update={"charspan": (0, len(text))})
        item = doc.add_text(label=DocItemLabel.CAPTION, text=text, parent=pic, prov=prov)
        pic.captions.append(item.get_ref())
    add_note(warnings, stats.note())
    return stats
