"""Figures described by the vision model (#18): src/domain/rag/figures.py and its three callers.

Requirements (issue #18, Tony 2026-12-24): pages read by the vision model describe figures
through the page prompt; images in text-layer PDFs and Office files get one vision call each;
small images are skipped; a figure counts as one page against the daily and per-file page caps,
plus max_figures_per_file; over a cap the figure has no description and the file still indexes
with a note; no vision model = figures skipped as before. The vision model is a scripted stub.
"""

import threading
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from src.config.model import ParsingConfig, VisionModelConfig
from src.domain.rag import pdf_text_layer
from src.domain.rag.cloud_parser import DEFAULT_PROMPT, CONTINUE_TOKEN, CloudDocumentParser
from src.domain.rag.docling_loader import _refine_chunks_for_token_budget, docling_convert_once
from src.domain.rag.figures import (
    FigureDescriber,
    MIN_PAGE_SHARE,
    describe_docling_pictures,
    is_small,
)
from src.domain.rag.usage_budget import DailyBudget
from tests.pdf_fixtures import make_pdf


class _WordTok:
    def encode(self, text, add_special_tokens=False):
        return text.split()


@pytest.fixture(autouse=True)
def _word_tokenizer(monkeypatch):
    monkeypatch.setattr("src.domain.rag.docling_loader.get_hf_tokenizer", lambda name: _WordTok())


class _Status(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        import httpx
        self.response = httpx.Response(status)


class _StubVision:
    """Describes an image by its colour: the stub reads the first pixel of the PNG it is sent."""

    def __init__(self, fail_colours=(), status=None):
        self.calls = []
        self.asks = []
        self.reply = None
        self.fail_colours = set(fail_colours)
        self.status = status
        self.closed = False
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        import base64
        import io
        url = kw["messages"][1]["content"][1]["image_url"]["url"]
        img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
        colour = _NAMES.get(img.getpixel((5, 5)), "unknown")
        with self._lock:
            self.calls.append(colour)
            self.asks.append(kw["messages"][1]["content"][0]["text"])
        if self.status:
            raise _Status(self.status)
        if colour in self.fail_colours:
            raise _Status(400)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=self.reply or f"A {colour} bar chart of sales, 2024: 42 units."),
            finish_reason="stop")])

    def close(self):
        self.closed = True


_COLOURS = {"red": (200, 30, 30), "green": (30, 160, 60), "blue": (30, 60, 200), "gray": (120, 120, 120)}
_NAMES = {v: k for k, v in _COLOURS.items()}


def _chart(colour, size=(600, 400)):
    img = Image.new("RGB", size, _COLOURS[colour])
    ImageDraw.Draw(img).rectangle([size[0] // 3, size[1] // 3, size[0] // 2, size[1] - 10], fill="white")
    return img


def _cfg(**kw):
    vision = VisionModelConfig(model="vlm", base_url="http://v/v1", max_retries=kw.pop("max_retries", 1))
    return ParsingConfig(vision=vision, **kw)


def _describer(stub, budget=None, **kw):
    return FigureDescriber(_cfg(**kw), client_factory=lambda: stub, sleep=lambda s: None,
                           budget=budget or DailyBudget())


def _pdf_with_images(path, pages, images):
    """A text PDF (one line per page) with ``images`` = [(page index, PIL image, (x, y, w, h))]."""
    import pypdfium2 as pdfium
    tmp = str(path) + ".src.pdf"
    # A page with an image needs MIN_PAGE_CHARS of text not to count as a scan.
    make_pdf(tmp, [f"{p} This page has a text layer." if p else "" for p in pages])
    pdf = pdfium.PdfDocument(tmp)
    for index, image, (x, y, w, h) in images:
        page = pdf[index]
        obj = pdfium.PdfImage.new(pdf)
        obj.set_bitmap(pdfium.PdfBitmap.from_pil(image))
        obj.set_matrix(pdfium.PdfMatrix().scale(w, h).translate(x, y))
        page.insert_obj(obj)
        page.gen_content()
    pdf.save(str(path))
    pdf.close()
    return str(path)


def _figure_records(records):
    return [r for r in records if r.get("content_type") == "picture"]


# ---------------------------------------------------------------- which images are figures

class TestSmallImages:
    def test_icons_are_small_and_charts_are_not(self):
        assert is_small(32, 32)            # an icon
        assert is_small(800, 40)           # a rule or banner strip
        assert not is_small(600, 400)      # a chart
        assert not is_small(600, 400, page_share=0.2)

    def test_a_high_resolution_logo_drawn_small_is_skipped(self):
        assert is_small(1200, 400, page_share=MIN_PAGE_SHARE / 2)
        assert not is_small(1200, 400, page_share=MIN_PAGE_SHARE * 2)


# ---------------------------------------------------------------- text-layer PDFs

class TestTextLayerFigures:
    def test_chart_is_described_and_logo_and_icon_are_skipped(self, tmp_path):
        path = _pdf_with_images(tmp_path / "r.pdf", ["Quarterly report text.", "Second page."], [
            (0, _chart("blue"), (100, 300, 300, 200)),      # a chart: 12 % of the page
            (0, _chart("red", (1200, 400)), (20, 800, 60, 20)),  # a logo drawn small: 0.2 %
            (1, _chart("green", (32, 32)), (100, 400, 32, 32)),  # an icon
        ])
        stub = _StubVision()
        warnings = {}
        full, records = pdf_text_layer.parse(path, "r.pdf", max_tokens=200, warnings=warnings,
                                             figures=_describer(stub))
        assert stub.calls == ["blue"]
        figs = _figure_records(records)
        assert [f["text"] for f in figs] == ["[Figure: A blue bar chart of sales, 2024: 42 units.]"]
        assert figs[0]["page_no"] == 1
        assert "Quarterly report text." in full and "42 units" in full
        assert not warnings.get("warning")

    def test_without_a_vision_model_the_pdf_parses_as_before(self, tmp_path):
        path = _pdf_with_images(tmp_path / "r.pdf", ["Quarterly report text."],
                                [(0, _chart("blue"), (100, 300, 300, 200))])
        assert FigureDescriber.from_config(SimpleNamespace(parsing=ParsingConfig())) is None
        before = pdf_text_layer.parse(path, "r.pdf", max_tokens=200)
        assert pdf_text_layer.parse(path, "r.pdf", max_tokens=200, figures=None) == before
        assert not _figure_records(before[1]) and "Figure" not in before[0]

    def test_document_loader_skips_figures_without_a_vision_model(self, tmp_path, monkeypatch):
        from src.domain.rag.document_loader import DocumentLoader
        cfg = SimpleNamespace(rag=SimpleNamespace(parsing=ParsingConfig()))
        monkeypatch.setattr("src.config.config_manager.Config.get_config_model", lambda: cfg)
        assert DocumentLoader._page_parser_for("a.pdf") is pdf_text_layer.parse
        assert DocumentLoader._figure_describer() is None

    def test_document_loader_describes_figures_with_text_pdfs_and_a_vision_model(self, monkeypatch):
        from src.domain.rag.document_loader import DocumentLoader
        rag = SimpleNamespace(parsing=_cfg(pdf="text"))
        monkeypatch.setattr("src.config.config_manager.Config.get_config_model",
                            lambda: SimpleNamespace(rag=rag))
        parser = DocumentLoader._page_parser_for("a.pdf")
        assert parser.func is pdf_text_layer.parse
        assert isinstance(parser.keywords["figures"], FigureDescriber)
        assert isinstance(DocumentLoader._figure_describer(), FigureDescriber)

    def test_a_large_image_once_described_drops_the_page_marker(self, tmp_path):
        path = _pdf_with_images(tmp_path / "r.pdf", ["Chart page."],
                                [(0, _chart("blue"), (0, 0, 595, 700))])
        _, before = pdf_text_layer.parse(path, "r.pdf", max_tokens=200, warnings=(w0 := {}))
        assert "most of this page is an image" in " ".join(r["text"] for r in before)
        assert w0["missing_pages"] == [1]
        warnings = {}
        _, records = pdf_text_layer.parse(path, "r.pdf", max_tokens=200, warnings=warnings,
                                          figures=_describer(_StubVision()))
        assert "most of this page is an image" not in " ".join(r["text"] for r in records)
        assert len(_figure_records(records)) == 1 and not warnings.get("warning")

    def test_a_scanned_page_is_not_described_as_a_figure(self, tmp_path):
        path = _pdf_with_images(tmp_path / "r.pdf", ["Text page.", ""],
                                [(1, _chart("blue"), (0, 0, 595, 842))])
        stub = _StubVision()
        _, records = pdf_text_layer.parse(path, "r.pdf", max_tokens=200, figures=_describer(stub))
        assert stub.calls == [] and not _figure_records(records)

    def test_a_repeated_image_is_described_once(self, tmp_path):
        logo = _chart("gray")
        path = _pdf_with_images(tmp_path / "r.pdf", ["One.", "Two.", "Three."],
                                [(i, logo, (100, 300, 300, 200)) for i in range(3)])
        stub = _StubVision()
        _, records = pdf_text_layer.parse(path, "r.pdf", max_tokens=200, figures=_describer(stub))
        assert stub.calls == ["gray"] and len(_figure_records(records)) == 1


# ---------------------------------------------------------------- caps and failures

def _three_figure_pdf(tmp_path):
    return _pdf_with_images(tmp_path / "r.pdf", ["One.", "Two.", "Three."], [
        (0, _chart("red"), (100, 300, 300, 200)),
        (1, _chart("green"), (100, 300, 300, 200)),
        (2, _chart("blue"), (100, 300, 300, 200)),
    ])


class TestCaps:
    def test_figure_cap_leaves_the_rest_undescribed_and_says_so(self, tmp_path):
        stub = _StubVision()
        warnings = {}
        full, records = pdf_text_layer.parse(_three_figure_pdf(tmp_path), "r.pdf", max_tokens=200,
                                             warnings=warnings,
                                             figures=_describer(stub, max_figures_per_file=1))
        assert stub.calls == ["red"] and len(_figure_records(records)) == 1
        assert "Three." in full  # the file still indexes
        assert "2 figure(s) not described: rag.parsing.max_figures_per_file (1)" in warnings["warning"]

    def test_figures_count_against_the_per_file_page_cap(self, tmp_path):
        stub = _StubVision()
        warnings = {}
        pdf_text_layer.parse(_three_figure_pdf(tmp_path), "r.pdf", max_tokens=200, warnings=warnings,
                             figures=_describer(stub, max_pages_per_file=2))
        assert sorted(stub.calls) == ["green", "red"]
        assert "1 figure(s) not described: rag.parsing.max_pages_per_file (2)" in warnings["warning"]

    def test_figures_share_the_daily_page_budget(self, tmp_path):
        budget = DailyBudget()
        assert budget.try_consume("vision_pages", 3, 5)  # pages a vision-read file used today
        stub = _StubVision()
        warnings = {}
        pdf_text_layer.parse(_three_figure_pdf(tmp_path), "r.pdf", max_tokens=200, warnings=warnings,
                             figures=_describer(stub, budget=budget, max_pages_per_day=5))
        assert sorted(stub.calls) == ["green", "red"] and budget.used("vision_pages") == 5
        assert "rag.parsing.max_pages_per_day (5)" in warnings["warning"]

    def test_unlimited_caps_describe_every_figure(self, tmp_path):
        stub = _StubVision()
        pdf_text_layer.parse(_three_figure_pdf(tmp_path), "r.pdf", max_tokens=200,
                             figures=_describer(stub, max_figures_per_file=0, max_pages_per_file=0))
        assert sorted(stub.calls) == ["blue", "green", "red"]


class TestFailures:
    def test_one_failed_figure_is_left_out_and_noted(self, tmp_path):
        stub = _StubVision(fail_colours={"green"})
        warnings = {}
        full, records = pdf_text_layer.parse(_three_figure_pdf(tmp_path), "r.pdf", max_tokens=200,
                                             warnings=warnings, figures=_describer(stub))
        texts = [r["text"] for r in _figure_records(records)]
        assert len(texts) == 2 and not any("green" in t for t in texts)
        assert "Two." in full
        assert "1 figure(s) not described: the vision model failed on them" in warnings["warning"]
        assert stub.calls.count("green") == 1  # a request the model refuses (HTTP 400) is not retried

    def test_a_retryable_error_is_retried(self, tmp_path):
        stub = _StubVision()
        calls = {"n": 0}
        create = stub.chat.completions.create

        def flaky(**kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _Status(503)
            return create(**kw)
        stub.chat.completions.create = flaky
        path = _pdf_with_images(tmp_path / "r.pdf", ["One."], [(0, _chart("red"), (100, 300, 300, 200))])
        _, records = pdf_text_layer.parse(path, "r.pdf", max_tokens=200, figures=_describer(stub))
        assert calls["n"] == 2 and len(_figure_records(records)) == 1

    def test_a_refused_key_stops_the_other_calls(self, tmp_path):
        stub = _StubVision(status=401)
        warnings = {}
        full, _ = pdf_text_layer.parse(_three_figure_pdf(tmp_path), "r.pdf", max_tokens=200,
                                       warnings=warnings,
                                       figures=_describer(stub, max_concurrency=1))
        assert len(stub.calls) == 1 and "One." in full
        assert "3 figure(s) not described: the vision model failed on them" in warnings["warning"]


# ---------------------------------------------------------------- Office documents

def _docx(path):
    import docx
    chart = path.parent / "chart.png"
    _chart("blue").save(chart)
    icon = path.parent / "icon.png"
    _chart("red", (32, 32)).save(icon)
    d = docx.Document()
    d.add_heading("Report", 1)
    d.add_paragraph("Before the figure.")
    d.add_picture(str(chart), width=docx.shared.Inches(4))
    d.add_paragraph("After the figure.")
    d.add_picture(str(icon))
    d.save(path)
    return str(path)


def _pptx(path):
    import pptx
    from pptx.util import Inches
    chart = path.parent / "chart.png"
    _chart("green").save(chart)
    p = pptx.Presentation()
    s = p.slides.add_slide(p.slide_layouts[5])
    s.shapes.title.text = "Sales"
    s.shapes.add_picture(str(chart), Inches(1), Inches(2))
    s2 = p.slides.add_slide(p.slide_layouts[5])
    s2.shapes.title.text = "Second slide"
    p.save(path)
    return str(path)


class TestOfficeFigures:
    def test_docx_picture_is_described_in_place_and_icon_skipped(self, tmp_path):
        stub = _StubVision()
        report = {}
        full, records = docling_convert_once(_docx(tmp_path / "r.docx"), "r.docx", max_tokens=200,
                                             report=report, figures=_describer(stub))
        assert stub.calls == ["blue"]
        texts = [r["text"] for r in records]
        fig = next(i for i, t in enumerate(texts) if t.startswith("[Figure: A blue"))
        assert records[fig]["content_type"] == "picture" and records[fig]["headings"] == ["Report"]
        assert full.index("Before the figure.") < full.index("[Figure: A blue") < full.index("After the figure.")
        assert not report.get("warning")

    def test_pptx_picture_carries_its_slide(self, tmp_path):
        stub = _StubVision()
        _, records = docling_convert_once(_pptx(tmp_path / "r.pptx"), "r.pptx", max_tokens=200,
                                          figures=_describer(stub))
        figs = _figure_records(records)
        assert len(figs) == 1 and figs[0]["page_no"] == 1 and "green" in figs[0]["text"]

    def test_office_without_a_vision_model_drops_pictures_as_before(self, tmp_path):
        _, records = docling_convert_once(_docx(tmp_path / "r.docx"), "r.docx", max_tokens=200)
        assert not _figure_records(records)
        assert describe_docling_pictures(object(), None, "r.docx") is None

    def test_office_figure_cap_note(self, tmp_path):
        stub = _StubVision()
        report = {}
        docling_convert_once(_docx(tmp_path / "r.docx"), "r.docx", max_tokens=200, report=report,
                             figures=_describer(stub, max_figures_per_file=0, max_pages_per_file=0,
                                                max_pages_per_day=0))
        assert stub.calls == ["blue"] and not report.get("warning")
        stub2 = _StubVision()
        report2 = {}
        budget = DailyBudget()
        budget.try_consume("vision_pages", 1, 1)
        docling_convert_once(_docx(tmp_path / "r2.docx"), "r2.docx", max_tokens=200, report=report2,
                             figures=_describer(stub2, budget=budget, max_pages_per_day=1))
        assert stub2.calls == [] and "max_pages_per_day (1)" in report2["warning"]


# ---------------------------------------------------------------- vision-read pages

class TestVisionPages:
    def test_page_prompt_asks_for_a_full_description_and_keeps_continuation(self):
        assert "[Figure: <description>]" in DEFAULT_PROMPT
        assert "1 to 3 sentences" in DEFAULT_PROMPT and "axis labels" in DEFAULT_PROMPT
        assert CONTINUE_TOKEN in DEFAULT_PROMPT

    def test_a_figure_paragraph_from_a_page_is_its_own_picture_passage(self, tmp_path):
        path = make_pdf(tmp_path / "v.pdf", ["one", "two"])

        class _Pages:
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **kw):
                no = 1 if "Page 1 of" in kw["messages"][1]["content"][0]["text"] else 2
                text = ("# Sales\n\nRevenue grew this year and the table below" if no == 1 else
                        f"{CONTINUE_TOKEN}\nshows it.\n\n[Figure: Bar chart 'Revenue by year', "
                        "2023: 10, 2024: 14 (million USD).]\n\nClosing words.")
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=text), finish_reason="stop")])

        parser = CloudDocumentParser(_cfg(max_concurrency=1), client_factory=_Pages,
                                     sleep=lambda s: None, budget=DailyBudget())
        full, records = parser.parse(path, "v.pdf", max_tokens=200)
        assert "the table below shows it." in full  # continuation still glued
        figs = _figure_records(records)
        assert len(figs) == 1 and figs[0]["page_no"] == 2 and "2024: 14" in figs[0]["text"]
        assert all("Figure" not in r["text"] for r in records if r["content_type"] != "picture")


class TestPicturePassages:
    def test_a_figure_is_never_merged_with_small_neighbours(self):
        recs = _refine_chunks_for_token_budget([
            {"text": "Short intro.", "headings": ["A"]},
            {"text": "[Figure: A pie chart.]", "headings": ["A"], "content_type": "picture"},
            {"text": "Short outro.", "headings": ["A"]},
        ], _WordTok(), 100)
        assert [r["text"] for r in recs] == ["Short intro.", "[Figure: A pie chart.]", "Short outro."]
        assert [r["content_type"] for r in recs] == [None, "picture", None]


class TestImageBytes:
    def test_transparent_parts_are_sent_white_not_black(self):
        import io
        from src.domain.rag.figures import png_bytes
        img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        ImageDraw.Draw(img).rectangle([50, 50, 150, 150], fill=(30, 60, 200, 255))
        sent = Image.open(io.BytesIO(png_bytes(img))).convert("RGB")
        assert sent.getpixel((5, 5)) == (255, 255, 255)
        assert sent.getpixel((100, 100)) == (30, 60, 200)


class TestLanguage:
    def test_a_traditional_chinese_document_gets_traditional_chinese_descriptions(self, tmp_path):
        import docx
        chart = tmp_path / "c.png"
        _chart("blue").save(chart)
        d = docx.Document()
        d.add_paragraph("本報告整理客服中心上半年的來電狀況，下圖為每個月份的來電數量與趋勢說明。")
        d.add_picture(str(chart))
        d.save(tmp_path / "zh.docx")
        stub = _StubVision()
        stub.reply = "長條圖顯示客服來電数量，六月最多。"  # 数 is Simplified; the document never uses it
        _, records = docling_convert_once(str(tmp_path / "zh.docx"), "zh.docx", max_tokens=200,
                                          figures=_describer(stub))
        assert stub.asks == ["Describe this figure in Traditional Chinese."]
        assert _figure_records(records)[0]["text"] == "[Figure: 長條圖顯示客服來電數量，六月最多。]"

    def test_a_latin_script_document_gets_english_descriptions(self, tmp_path):
        stub = _StubVision()
        docling_convert_once(_docx(tmp_path / "r.docx"), "r.docx", max_tokens=200, figures=_describer(stub))
        assert stub.asks == ["Describe this figure in English."]
