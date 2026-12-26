"""
Professional PDF report builder using ReportLab Platypus.

Layout:
  Page 1  — Cover / KPI dashboard
  Page 2  — Revenue vs Expenses trend chart (full width)
  Page 3  — Expense breakdown + Monthly profit (side-by-side)
  Page 4+ — AI-written narrative (sections + recommendations)
"""

from __future__ import annotations

import re
from datetime import datetime
from io import BytesIO
from typing import Dict

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
)
from reportlab.platypus.flowables import KeepTogether

from .data_processor import FinancialMetrics
from .llm_report import ReportSections

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

NAVY        = colors.HexColor("#1B2A4A")
BLUE        = colors.HexColor("#2E86AB")
TEAL        = colors.HexColor("#14A49D")
GREEN       = colors.HexColor("#27AE60")
CRIMSON     = colors.HexColor("#C0392B")
AMBER       = colors.HexColor("#E67E22")
LIGHT_BG    = colors.HexColor("#F7F9FC")
CARD_BG     = colors.HexColor("#EEF3FA")
DIVIDER     = colors.HexColor("#D0DCF0")
MID_GREY    = colors.HexColor("#8795A1")
DARK_TEXT   = colors.HexColor("#2C3E50")
WHITE       = colors.white

PAGE_W, PAGE_H = A4          # 595.28 × 841.89 pt
MARGIN = 2.2 * cm

# ---------------------------------------------------------------------------
# Paragraph styles
# ---------------------------------------------------------------------------

def _build_styles() -> dict:
    base = getSampleStyleSheet()
    s = {}

    s["h1"] = ParagraphStyle(
        "h1", fontName="Helvetica-Bold", fontSize=22, textColor=NAVY,
        spaceAfter=6, spaceBefore=10, leading=26,
    )
    s["h2"] = ParagraphStyle(
        "h2", fontName="Helvetica-Bold", fontSize=14, textColor=NAVY,
        spaceAfter=6, spaceBefore=14, leading=18, borderPad=(0, 0, 4, 0),
    )
    s["h3"] = ParagraphStyle(
        "h3", fontName="Helvetica-Bold", fontSize=11, textColor=BLUE,
        spaceAfter=4, spaceBefore=10, leading=14,
    )
    s["body"] = ParagraphStyle(
        "body", fontName="Helvetica", fontSize=10, textColor=DARK_TEXT,
        spaceAfter=8, leading=15, alignment=TA_JUSTIFY,
    )
    s["body_small"] = ParagraphStyle(
        "body_small", fontName="Helvetica", fontSize=9, textColor=DARK_TEXT,
        spaceAfter=6, leading=13, alignment=TA_JUSTIFY,
    )
    s["caption"] = ParagraphStyle(
        "caption", fontName="Helvetica-Oblique", fontSize=8, textColor=MID_GREY,
        spaceAfter=4, leading=11, alignment=TA_CENTER,
    )
    s["kpi_value"] = ParagraphStyle(
        "kpi_value", fontName="Helvetica-Bold", fontSize=20, textColor=NAVY,
        leading=24, alignment=TA_CENTER,
    )
    s["kpi_label"] = ParagraphStyle(
        "kpi_label", fontName="Helvetica", fontSize=8.5, textColor=MID_GREY,
        leading=12, alignment=TA_CENTER, spaceAfter=2,
    )
    s["kpi_delta"] = ParagraphStyle(
        "kpi_delta", fontName="Helvetica-Bold", fontSize=8.5, leading=11,
        alignment=TA_CENTER,
    )
    s["cover_meta"] = ParagraphStyle(
        "cover_meta", fontName="Helvetica", fontSize=9.5, textColor=MID_GREY,
        leading=14, alignment=TA_LEFT,
    )
    s["rec_num"] = ParagraphStyle(
        "rec_num", fontName="Helvetica-Bold", fontSize=28, textColor=BLUE,
        leading=32, alignment=TA_CENTER,
    )
    s["footer"] = ParagraphStyle(
        "footer", fontName="Helvetica", fontSize=7.5, textColor=MID_GREY,
        leading=10, alignment=TA_CENTER,
    )
    return s


# ---------------------------------------------------------------------------
# Page templates (header / footer callbacks)
# ---------------------------------------------------------------------------

def _page_header_footer(canvas, doc, metrics: FinancialMetrics, is_cover=False):
    canvas.saveState()

    if is_cover:
        # Full-width navy header bar
        canvas.setFillColor(NAVY)
        canvas.rect(0, PAGE_H - 3.8 * cm, PAGE_W, 3.8 * cm, fill=1, stroke=0)

        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica-Bold", 20)
        canvas.drawString(MARGIN, PAGE_H - 1.9 * cm, "Financial Health Report")
        canvas.setFont("Helvetica", 11)
        canvas.drawString(MARGIN, PAGE_H - 2.65 * cm, metrics.period_label)

        # Thin accent stripe
        canvas.setFillColor(BLUE)
        canvas.rect(0, PAGE_H - 4.1 * cm, PAGE_W, 0.3 * cm, fill=1, stroke=0)

    else:
        # Thin top bar for inner pages
        canvas.setFillColor(NAVY)
        canvas.rect(0, PAGE_H - 1.0 * cm, PAGE_W, 1.0 * cm, fill=1, stroke=0)
        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(MARGIN, PAGE_H - 0.68 * cm, "FINANCIAL HEALTH REPORT")
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 0.68 * cm, metrics.period_label)

    # Footer
    canvas.setFillColor(MID_GREY)
    canvas.setFont("Helvetica", 7.5)
    footer_y = 0.7 * cm
    canvas.drawString(MARGIN, footer_y, "CONFIDENTIAL — For Board Use Only")
    canvas.drawRightString(
        PAGE_W - MARGIN, footer_y,
        f"Page {doc.page}  ·  Generated {datetime.today().strftime('%d %B %Y')}  ·  AI Financial Analytics"
    )
    canvas.setStrokeColor(DIVIDER)
    canvas.line(MARGIN, footer_y + 0.45 * cm, PAGE_W - MARGIN, footer_y + 0.45 * cm)

    canvas.restoreState()


# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------

def _kpi_cards(metrics: FinancialMetrics, styles: dict) -> Table:
    def _fmt(val: float) -> str:
        if abs(val) >= 1_000_000:
            return f"${val / 1_000_000:.2f}M"
        return f"${val / 1_000:.0f}K"

    margin_color = GREEN if metrics.profit_margin >= 0 else CRIMSON
    profit_color = GREEN if metrics.net_profit >= 0 else CRIMSON

    cards = [
        ("TOTAL REVENUE",  _fmt(metrics.total_revenue),
         f"+{metrics.avg_revenue_growth:.1f}% avg MoM growth", BLUE),
        ("TOTAL EXPENSES", _fmt(metrics.total_expenses),
         f"{len(metrics.expense_categories)} categories tracked", AMBER),
        ("NET PROFIT",     _fmt(metrics.net_profit),
         "Profitable period" if metrics.net_profit >= 0 else "Net cash-negative", profit_color),
        ("PROFIT MARGIN",  f"{metrics.profit_margin:.1f}%",
         f"Annualised CAGR {metrics.revenue_cagr:.1f}%", margin_color),
    ]

    row = []
    for label, value, delta, accent_color in cards:
        cell = Table(
            [
                [Paragraph(label, styles["kpi_label"])],
                [Paragraph(value, ParagraphStyle(
                    "kv", fontName="Helvetica-Bold", fontSize=22,
                    textColor=accent_color, leading=26, alignment=TA_CENTER))],
                [Paragraph(delta, ParagraphStyle(
                    "kd", fontName="Helvetica", fontSize=8, textColor=MID_GREY,
                    leading=11, alignment=TA_CENTER))],
            ],
            colWidths=[3.8 * cm],
        )
        cell.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, -1), CARD_BG),
            ("TOPPADDING",  (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
            ("LINEBELOW",   (0, 0), (-1, 0), 2, accent_color),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [CARD_BG]),
        ]))
        row.append(cell)

    tbl = Table([row], colWidths=[4.2 * cm] * 4, hAlign="CENTER")
    tbl.setStyle(TableStyle([
        ("LEFTPADDING",   (0, 0), (-1, -1), 4),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 4),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return tbl


# ---------------------------------------------------------------------------
# Narrative text rendering
# ---------------------------------------------------------------------------

def _section_heading(title: str, styles: dict):
    return [
        Spacer(1, 0.3 * cm),
        Paragraph(title, styles["h2"]),
        HRFlowable(width="100%", thickness=1, color=DIVIDER, spaceAfter=8),
    ]


def _render_text_block(text: str, styles: dict):
    """Convert LLM text into formatted flowables."""
    flowables = []
    paragraphs = re.split(r"\n{2,}", text.strip())

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Numbered recommendation headers e.g. "1. Expand..."
        if re.match(r"^\d+\.\s+\*\*", para) or re.match(r"^\d+\.\s+[A-Z]", para):
            # Extract number and content
            m = re.match(r"^(\d+)\.\s+(.*)", para, re.DOTALL)
            if m:
                num, content = m.group(1), m.group(2)
                # Bold first line if it's a heading
                first_line = content.split("\n")[0].strip().strip("*")
                rest = "\n".join(content.split("\n")[1:]).strip()

                rec_row = Table(
                    [[
                        Paragraph(num, ParagraphStyle(
                            "rn", fontName="Helvetica-Bold", fontSize=22,
                            textColor=WHITE, leading=28, alignment=TA_CENTER,
                        )),
                        Table(
                            [[Paragraph(first_line, styles["h3"])]] +
                            ([[Paragraph(_clean(rest), styles["body_small"])]] if rest else []),
                            colWidths=[(PAGE_W - 2 * MARGIN - 2 * cm)],
                        ),
                    ]],
                    colWidths=[1.5 * cm, PAGE_W - 2 * MARGIN - 2.0 * cm],
                )
                rec_row.setStyle(TableStyle([
                    ("BACKGROUND",   (0, 0), (0, 0), BLUE),
                    ("VALIGN",       (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING",  (0, 0), (0, 0), 4),
                    ("RIGHTPADDING", (0, 0), (0, 0), 4),
                    ("TOPPADDING",   (0, 0), (0, 0), 8),
                    ("BOTTOMPADDING",(0, 0), (0, 0), 8),
                    ("TOPPADDING",   (1, 0), (1, 0), 6),
                    ("LEFTPADDING",  (1, 0), (1, 0), 10),
                    ("RIGHTPADDING", (1, 0), (1, 0), 4),
                    ("LINEBELOW",    (0, 0), (-1, -1), 0.5, DIVIDER),
                ]))
                flowables.append(Spacer(1, 0.2 * cm))
                flowables.append(rec_row)
                continue

        # Bullet points
        if para.startswith(("- ", "• ", "* ")):
            lines = para.split("\n")
            for line in lines:
                line = line.lstrip("-•* ").strip()
                if line:
                    flowables.append(
                        Paragraph(f"&bull;&nbsp;&nbsp;{_clean(line)}", styles["body_small"])
                    )
            continue

        # Bold heading within section (e.g. **Revenue Performance**)
        if para.startswith("**") and para.count("**") >= 2:
            clean = para.strip("*").strip()
            flowables.append(Spacer(1, 0.15 * cm))
            flowables.append(Paragraph(clean, styles["h3"]))
            continue

        flowables.append(Paragraph(_clean(para), styles["body"]))

    return flowables


def _clean(text: str) -> str:
    """Escape XML-sensitive chars and convert markdown bold to ReportLab tags."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # **bold** → <b>bold</b>
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    # *italic* → <i>italic</i>
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    return text


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_pdf(
    metrics: FinancialMetrics,
    report: ReportSections,
    charts: Dict[str, BytesIO],
) -> BytesIO:
    """Assemble the complete PDF and return it as a BytesIO buffer."""

    output = BytesIO()
    styles = _build_styles()

    # ---- Document setup --------------------------------------------------
    cover_frame = Frame(
        MARGIN, 1.8 * cm,
        PAGE_W - 2 * MARGIN,
        PAGE_H - 6.2 * cm,   # leave room for tall cover header
        id="cover",
    )
    inner_frame = Frame(
        MARGIN, 1.8 * cm,
        PAGE_W - 2 * MARGIN,
        PAGE_H - 3.2 * cm,   # slimmer top bar for inner pages
        id="inner",
    )

    doc = BaseDocTemplate(
        output,
        pagesize=A4,
        rightMargin=MARGIN, leftMargin=MARGIN,
        topMargin=4.3 * cm, bottomMargin=1.8 * cm,
    )

    cover_tpl = PageTemplate(
        id="cover",
        frames=[cover_frame],
        onPage=lambda c, d: _page_header_footer(c, d, metrics, is_cover=True),
    )
    inner_tpl = PageTemplate(
        id="inner",
        frames=[inner_frame],
        onPage=lambda c, d: _page_header_footer(c, d, metrics, is_cover=False),
    )
    doc.addPageTemplates([cover_tpl, inner_tpl])

    story = []

    # ======================================================================
    # PAGE 1 — COVER / KPI DASHBOARD
    # ======================================================================
    story.append(NextPageTemplate("cover"))

    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph("BOARD OF DIRECTORS", ParagraphStyle(
        "subhead", fontName="Helvetica", fontSize=10, textColor=MID_GREY,
        leading=14, spaceAfter=2,
    )))
    story.append(Paragraph(
        f"Prepared by Financial Analytics  ·  {datetime.today().strftime('%B %d, %Y')}",
        styles["cover_meta"],
    ))
    story.append(Spacer(1, 0.5 * cm))

    # Horizontal rule
    story.append(HRFlowable(width="100%", thickness=1.5, color=DIVIDER, spaceAfter=12))

    # KPI cards
    story.append(_kpi_cards(metrics, styles))
    story.append(Spacer(1, 0.5 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=DIVIDER, spaceAfter=10))

    # Summary intro
    summary_intro = (
        f"This report covers <b>{metrics.period_months} months</b> of financial activity "
        f"({metrics.period_label}). Total revenue of <b>${metrics.total_revenue:,.0f}</b> was "
        f"recorded against expenses of <b>${metrics.total_expenses:,.0f}</b>, yielding a net "
        f"{'profit' if metrics.is_profitable else 'loss'} of "
        f"<b>${abs(metrics.net_profit):,.0f}</b> and an overall profit margin of "
        f"<b>{metrics.profit_margin:.1f}%</b>. The AI-generated narrative on the following "
        f"pages provides a full analysis and strategic recommendations."
    )
    story.append(Paragraph(summary_intro, styles["body"]))

    if metrics.anomalies:
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph(
            f"Warning: {len(metrics.anomalies)} anomal{'y' if len(metrics.anomalies)==1 else 'ies'} "
            "detected — see Anomalies & Concerns section for details.",
            ParagraphStyle("alert", fontName="Helvetica-Bold", fontSize=9.5,
                           textColor=AMBER, leading=13),
        ))

    # Top expense categories mini-table
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Top Expense Categories", styles["h3"]))

    top_cats = list(metrics.expense_categories.items())[:5]
    cat_data = [
        [Paragraph("<b>Category</b>", styles["body_small"]),
         Paragraph("<b>Total Spend</b>", styles["body_small"]),
         Paragraph("<b>Share</b>", styles["body_small"])]
    ]
    for cat, val in top_cats:
        share = val / metrics.total_expenses * 100 if metrics.total_expenses else 0
        cat_data.append([
            Paragraph(cat, styles["body_small"]),
            Paragraph(f"${val:,.0f}", styles["body_small"]),
            Paragraph(f"{share:.1f}%", styles["body_small"]),
        ])

    cat_tbl = Table(cat_data, colWidths=[8.5 * cm, 4 * cm, 3 * cm])
    cat_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR",    (0, 0), (-1, 0), WHITE),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [CARD_BG, WHITE]),
        ("GRID",         (0, 0), (-1, -1), 0.3, DIVIDER),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
    ]))
    story.append(cat_tbl)

    # ======================================================================
    # PAGE 2 — TREND CHART (full-width)
    # ======================================================================
    story.append(NextPageTemplate("inner"))
    story.append(PageBreak())

    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("Financial Charts", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=12))

    if "trend" in charts:
        charts["trend"].seek(0)
        img = Image(charts["trend"], width=PAGE_W - 2 * MARGIN, height=10 * cm)
        story.append(img)
        story.append(Paragraph(
            "Figure 1: Monthly revenue (blue) vs. expenses (red). "
            "Shaded regions indicate periods of surplus (green) or deficit (red). "
            "Annotations show net profit/loss per month.",
            styles["caption"],
        ))

    story.append(Spacer(1, 0.8 * cm))

    # ======================================================================
    # PAGE 3 — SIDE-BY-SIDE CHARTS
    # ======================================================================
    col_w = (PAGE_W - 2 * MARGIN - 0.6 * cm) / 2

    left_img  = right_img = None
    if "breakdown" in charts:
        charts["breakdown"].seek(0)
        left_img = Image(charts["breakdown"], width=col_w, height=8.5 * cm)
    if "profit" in charts:
        charts["profit"].seek(0)
        right_img = Image(charts["profit"], width=col_w, height=8.5 * cm)

    if left_img and right_img:
        chart_row = Table(
            [[left_img, right_img]],
            colWidths=[col_w, col_w],
        )
        chart_row.setStyle(TableStyle([
            ("VALIGN",       (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING",  (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(chart_row)

        caption_row = Table(
            [
                [Paragraph("Figure 2: Expense category breakdown (donut chart).", styles["caption"])],
                [Paragraph("Figure 3: Monthly net profit / loss. Green = profitable months.", styles["caption"])],
            ] if False else
            [[
                Paragraph("Figure 2: Expense category breakdown.", styles["caption"]),
                Paragraph("Figure 3: Monthly net profit / loss.", styles["caption"]),
            ]],
            colWidths=[col_w, col_w],
        )
        story.append(caption_row)

    # ======================================================================
    # PAGES 4+ — AI NARRATIVE
    # ======================================================================
    story.append(PageBreak())
    story.append(Paragraph("Financial Analysis", styles["h1"]))
    story.append(Paragraph(
        f"Period: {metrics.period_label}  ·  "
        f"Generated by AI Financial Analytics  ·  {datetime.today().strftime('%B %d, %Y')}",
        ParagraphStyle("sub", fontName="Helvetica", fontSize=9, textColor=MID_GREY, leading=13),
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=14))

    # Executive Summary
    if report.executive_summary:
        story.extend(_section_heading("Executive Summary", styles))
        story.extend(_render_text_block(report.executive_summary, styles))

    # Financial Performance Review
    if report.performance_review:
        story.extend(_section_heading("Financial Performance Review", styles))
        story.extend(_render_text_block(report.performance_review, styles))

    # Key Metrics Analysis
    if report.metrics_analysis:
        story.extend(_section_heading("Key Metrics Analysis", styles))
        story.extend(_render_text_block(report.metrics_analysis, styles))

    # Anomalies & Concerns
    if report.anomalies_concerns:
        story.extend(_section_heading("Anomalies & Concerns", styles))
        story.extend(_render_text_block(report.anomalies_concerns, styles))

    # Strategic Recommendations
    if report.recommendations:
        story.append(PageBreak())
        story.append(Paragraph("Strategic Recommendations", styles["h1"]))
        story.append(HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=14))
        story.append(Paragraph(
            "The following three recommendations are grounded in the financial data presented "
            "above and are intended for immediate board consideration.",
            styles["body"],
        ))
        story.append(Spacer(1, 0.3 * cm))
        story.extend(_render_text_block(report.recommendations, styles))

    # ---- Build ------------------------------------------------------------
    doc.build(story)
    output.seek(0)
    return output
