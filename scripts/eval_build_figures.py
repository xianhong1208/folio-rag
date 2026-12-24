"""Build the figure eval documents (#18): evals/rag/figures/documents/.

    uv run --no-project --with matplotlib --with python-docx --with python-pptx \\
        python scripts/eval_build_figures.py

Every document is made here from made-up data (public, no third-party content). The facts
the questions in evals/rag/figures/figure_qa.yaml ask about are drawn only inside an image
(a chart, a diagram, a table image, a photo-like scene); the text around it never states
them, so a question can only be answered from a figure description. Each document also
carries a small logo image, which figure parsing must skip.

PDFs are written by LibreOffice (``soffice --convert-to pdf``) from a .docx, so they have a
real text layer with the images embedded. matplotlib, python-docx and python-pptx are only
needed to rebuild the files, not by Folio.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "evals" / "rag" / "figures" / "documents"
plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans CJK TC", "Noto Sans CJK JP"]
plt.rcParams["svg.hashsalt"] = "folio"


def _save(fig, path: Path, dpi=110):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return path


def logo(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(1.6, 0.5))
    ax.axis("off")
    ax.text(0.5, 0.5, "Harborlight", ha="center", va="center", fontsize=11, color="#0a4f7a",
            fontweight="bold")
    return _save(fig, tmp / "logo.png", dpi=60)


def bar_revenue(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    q, v = ["Q1", "Q2", "Q3", "Q4"], [12.4, 15.1, 9.8, 18.6]
    bars = ax.bar(q, v, color="#2f6db5")
    ax.bar_label(bars, labels=[f"{x}" for x in v])
    ax.set_title("Harborlight revenue by quarter, 2025")
    ax.set_ylabel("Revenue (million USD)")
    return _save(fig, tmp / "revenue.png")


def line_temperature(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    days = [1, 2, 3, 4, 5, 6, 7]
    a = [3.1, 3.4, 3.0, 8.5, 4.2, 3.3, 3.2]
    b = [2.8, 2.9, 3.1, 3.0, 2.7, 6.9, 3.0]
    ax.plot(days, a, marker="o", label="Sensor A (door side)")
    ax.plot(days, b, marker="s", label="Sensor B (back wall)")
    ax.annotate("peak 8.5 °C", (4, 8.5), xytext=(4.6, 7.6), arrowprops={"arrowstyle": "->"})
    ax.annotate("6.9 °C", (6, 6.9), xytext=(6.2, 5.6), arrowprops={"arrowstyle": "->"})
    ax.set_title("Cold room 3 temperature, 1-7 March 2026")
    ax.set_xlabel("Day of March")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    return _save(fig, tmp / "temperature.png")


def calls_zh(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    months = ["1月", "2月", "3月", "4月", "5月", "6月"]
    v = [1200, 1350, 980, 1620, 1500, 1710]
    bars = ax.bar(months, v, color="#c0602a")
    ax.bar_label(bars)
    ax.set_title("2025 年上半年客服來電量")
    ax.set_ylabel("來電數（通）")
    return _save(fig, tmp / "calls.png")


def pie_share(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie([38, 27, 21, 14], labels=["Aster", "Brightwell", "Corvo", "Others"],
           autopct="%d%%", startangle=90)
    ax.set_title("Electric kettle market share, 2025")
    return _save(fig, tmp / "share.png")


def _box(ax, xy, text, w=2.2, h=0.8, color="#dde8f5"):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05",
                                fc=color, ec="#333333"))
    ax.text(x, y, text, ha="center", va="center", fontsize=10)


def _arrow(ax, a, b, label=None):
    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "lw": 1.4})
    if label:
        ax.text((a[0] + b[0]) / 2 + 0.1, (a[1] + b[1]) / 2 + 0.15, label, fontsize=8, color="#555555")


def architecture(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    pos = {"Web App": (1.5, 5.5), "API Gateway": (5, 5.5), "Auth Service": (5, 3.2),
           "Order Service": (8.8, 5.5), "PostgreSQL": (8.8, 3.2), "Kafka": (11, 3.2),
           "Billing Service": (11, 1.0)}
    for name, p in pos.items():
        _box(ax, p, name, w=1.9 if name != "Billing Service" else 2.0)
    _arrow(ax, (2.5, 5.5), (4, 5.5), "HTTPS")
    _arrow(ax, (5, 5.1), (5, 3.6), "check login")
    _arrow(ax, (6, 5.5), (7.8, 5.5))
    _arrow(ax, (8.8, 5.1), (8.8, 3.6), "writes")
    _arrow(ax, (9.6, 5.1), (10.8, 3.6), "order events")
    _arrow(ax, (11, 2.8), (11, 1.4))
    ax.set_title("Checkout system architecture")
    return _save(fig, tmp / "architecture.png")


def onboarding_zh(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 3)
    ax.axis("off")
    steps = ["報到", "領取筆電", "資安訓練", "主管面談", "試用期 90 天"]
    for i, s in enumerate(steps):
        _box(ax, (1.5 + i * 3, 1.5), s, w=2.2, color="#f5ead9")
        if i:
            _arrow(ax, (1.5 + (i - 1) * 3 + 1.15, 1.5), (1.5 + i * 3 - 1.15, 1.5))
    ax.set_title("新人到職流程")
    return _save(fig, tmp / "onboarding.png")


def price_table(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 1.8))
    ax.axis("off")
    t = ax.table(cellText=[["Basic", "$9", "10 GB"], ["Team", "$29", "100 GB"],
                           ["Enterprise", "$99", "1 TB"]],
                 colLabels=["Plan", "Price per month", "Storage"], loc="center", cellLoc="center")
    t.scale(1, 1.6)
    ax.set_title("Harborlight Cloud plans")
    return _save(fig, tmp / "prices.png")


def warehouse_scene(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 3), 14, 5.4, color="#9cc9ec"))          # sky
    ax.add_patch(plt.Rectangle((0, 0), 14, 3, color="#7d7d7d"))            # yard
    ax.add_patch(plt.Rectangle((1, 3), 12, 4, color="#b9b2a5"))            # warehouse
    for i, x in enumerate((2, 6, 10)):
        ax.add_patch(plt.Rectangle((x, 3), 2.2, 2.6, color="#5b5b5b"))     # dock doors
        ax.text(x + 1.1, 6.0, f"DOCK {i + 4}", ha="center", fontsize=11, color="black",
                fontweight="bold")
    ax.add_patch(plt.Rectangle((5.3, 1.0), 4.2, 2.2, color="#c62828"))     # truck box
    ax.add_patch(plt.Rectangle((9.5, 1.0), 1.6, 1.5, color="#8e1b1b"))     # cab
    for x in (6.0, 8.6, 10.4):
        ax.add_patch(plt.Circle((x, 0.9), 0.45, color="black"))
    ax.text(7.4, 2.0, "HL-204", ha="center", fontsize=14, color="white", fontweight="bold")
    return _save(fig, tmp / "warehouse.png")


def rainfall(tmp: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    cities, v = ["Taipei", "Kaohsiung", "Hualien"], [280, 410, 190]
    bars = ax.barh(cities, v, color="#3a8d5b")
    ax.bar_label(bars)
    ax.set_title("Rainfall in July 2025")
    ax.set_xlabel("Rainfall (mm)")
    return _save(fig, tmp / "rainfall.png")


# ---------------------------------------------------------------- documents

def docx_doc(path: Path, heading: str, before: str, image: Path, after: str, logo_png: Path,
             width_in: float = 5.5) -> Path:
    import docx
    from docx.shared import Inches
    d = docx.Document()
    d.core_properties.author = "Folio eval"
    d.add_picture(str(logo_png), width=Inches(0.9))
    d.add_heading(heading, 1)
    d.add_paragraph(before)
    d.add_picture(str(image), width=Inches(width_in))
    d.add_paragraph(after)
    d.save(path)
    return path


def pptx_doc(path: Path, title: str, image: Path, note: str, logo_png: Path) -> Path:
    import pptx
    from pptx.util import Inches, Pt
    p = pptx.Presentation()
    p.core_properties.author = "Folio eval"
    s = p.slides.add_slide(p.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.add_picture(str(logo_png), Inches(8.6), Inches(0.1), width=Inches(1.2))
    s.shapes.add_picture(str(image), Inches(1.2), Inches(1.6), width=Inches(7.6))
    box = s.shapes.add_textbox(Inches(1.2), Inches(6.6), Inches(7.6), Inches(0.6))
    box.text_frame.text = note
    box.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    p.save(path)
    return path


def to_pdf(docx_path: Path, out_dir: Path) -> Path:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out_dir),
                    str(docx_path)], check=True, capture_output=True, timeout=180)
    return out_dir / (docx_path.stem + ".pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        lg = logo(tmp)
        pdfs = {
            "fig-en-quarterly-revenue": ("Harborlight results 2025",
                "This report summarises Harborlight's results for the 2025 financial year. "
                "The chart below shows the revenue of each quarter.", bar_revenue(tmp),
                "The board reviewed these figures at its January meeting and approved the plan "
                "for the next year. Questions go to the finance team."),
            "fig-en-cold-room-temperature": ("Cold room monitoring report",
                "Two sensors record the temperature of cold room 3 every hour. The chart shows "
                "the daily maximum of each sensor during the first week of March.",
                line_temperature(tmp),
                "Facilities replaced the door seal after this week. Readings are kept for "
                "twelve months."),
            "fig-en-cloud-plan-prices": ("Harborlight Cloud plans",
                "Harborlight Cloud is sold in three plans. The table image below is the price "
                "list sent to resellers.", price_table(tmp),
                "Prices exclude tax. Annual billing is available on request."),
        }
        for stem, (h, before, img, after) in pdfs.items():
            src = docx_doc(tmp / f"{stem}.docx", h, before, img, after, lg)
            shutil.copyfile(to_pdf(src, tmp), OUT / f"{stem}.pdf")
        docx_doc(OUT / "fig-zh-customer-calls.docx", "客服中心月報",
                 "本報告整理客服中心 2025 年上半年的來電狀況，下圖為每月來電量。", calls_zh(tmp),
                 "客服中心將依此安排下半年的排班人力，相關問題請洽客服主管。", lg)
        docx_doc(OUT / "fig-zh-onboarding-flow.docx", "新人到職說明",
                 "歡迎加入公司。下圖是新進同仁從報到到試用期結束的流程。", onboarding_zh(tmp),
                 "各步驟的負責窗口請參考人資公告。", lg, width_in=6.2)
        docx_doc(OUT / "fig-en-july-rainfall.docx", "Weather summary for July",
                 "The weather office publishes a monthly summary for the three cities where "
                 "Harborlight has warehouses. The chart compares their rainfall.", rainfall(tmp),
                 "Warehouse managers use the summary to plan roof inspections.", lg)
        pptx_doc(OUT / "fig-en-kettle-market-share.pptx", "Kettle market 2025", pie_share(tmp),
                 "Source: retailer panel, all regions.", lg)
        pptx_doc(OUT / "fig-en-checkout-architecture.pptx", "Checkout architecture",
                 architecture(tmp), "Owned by the platform team.", lg)
        pptx_doc(OUT / "fig-en-warehouse-yard.pptx", "Warehouse yard, morning shift",
                 warehouse_scene(tmp), "Photo taken by the yard supervisor.", lg)
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
