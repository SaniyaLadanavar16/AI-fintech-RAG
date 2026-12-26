"""
Professional chart generation for the financial report.
Returns BytesIO PNG objects suitable for embedding in PDFs or Streamlit.
"""

from __future__ import annotations

from io import BytesIO
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — must come before pyplot import
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np

from .data_processor import FinancialMetrics

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

NAVY     = "#1B2A4A"
BLUE     = "#2E86AB"
TEAL     = "#14A49D"
CRIMSON  = "#C0392B"
GREEN    = "#27AE60"
AMBER    = "#E67E22"
LAVENDER = "#8E44AD"
SLATE    = "#5D6D7E"
LIGHT_BG = "#F7F9FC"
GRID     = "#E0E6EE"

CATEGORY_PALETTE = [BLUE, TEAL, AMBER, CRIMSON, GREEN, LAVENDER, SLATE,
                    "#F39C12", "#1ABC9C", "#E74C3C", "#3498DB", "#9B59B6"]

_FONT = "DejaVu Sans"

plt.rcParams.update({
    "font.family":       _FONT,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        GRID,
    "grid.linewidth":    0.7,
    "axes.facecolor":    LIGHT_BG,
    "figure.facecolor":  "white",
    "xtick.color":       SLATE,
    "ytick.color":       SLATE,
    "axes.labelcolor":   NAVY,
    "text.color":        NAVY,
})


def _fmt_currency(x: float, _) -> str:
    if abs(x) >= 1_000_000:
        return f"${x/1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"${x/1_000:.0f}K"
    return f"${x:.0f}"


def _month_labels(keys: List[str]) -> List[str]:
    """Convert 'YYYY-MM' period strings to readable labels like 'Jan 24'."""
    import pandas as pd
    labels = []
    for k in keys:
        try:
            labels.append(pd.Period(k, "M").strftime("%b '%y"))
        except Exception:
            labels.append(k)
    return labels


# ---------------------------------------------------------------------------
# Chart 1 — Revenue vs Expenses trend
# ---------------------------------------------------------------------------

def revenue_vs_expenses_chart(metrics: FinancialMetrics) -> BytesIO:
    months = sorted(metrics.monthly_revenue.keys())
    labels = _month_labels(months)
    revenues  = [metrics.monthly_revenue[m]  for m in months]
    expenses  = [metrics.monthly_expenses[m] for m in months]
    profits   = [metrics.monthly_profit[m]   for m in months]

    x = np.arange(len(months))

    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.patch.set_facecolor("white")

    # Shaded area between revenue and expenses
    ax.fill_between(x, revenues, expenses,
                    where=[r >= e for r, e in zip(revenues, expenses)],
                    alpha=0.12, color=GREEN, label="_nolegend_")
    ax.fill_between(x, revenues, expenses,
                    where=[r < e for r, e in zip(revenues, expenses)],
                    alpha=0.12, color=CRIMSON, label="_nolegend_")

    # Lines
    ax.plot(x, revenues, color=BLUE,    linewidth=2.5, marker="o", markersize=5,
            label="Revenue",  zorder=3)
    ax.plot(x, expenses, color=CRIMSON, linewidth=2.5, marker="s", markersize=5,
            label="Expenses", zorder=3)

    # Profit markers
    for i, p in enumerate(profits):
        color = GREEN if p >= 0 else CRIMSON
        ax.annotate(
            f"{'+'if p>=0 else ''}${p/1000:.0f}K",
            xy=(x[i], max(revenues[i], expenses[i])),
            xytext=(0, 10), textcoords="offset points",
            ha="center", fontsize=7, color=color, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_currency))
    ax.set_ylabel("Amount (USD)", fontsize=10, labelpad=8)
    ax.set_title("Revenue vs. Expenses — Monthly Trend", fontsize=13,
                 fontweight="bold", color=NAVY, pad=14)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    ax.set_xlim(-0.5, len(months) - 0.5)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Chart 2 — Expense category donut
# ---------------------------------------------------------------------------

def expense_breakdown_chart(metrics: FinancialMetrics) -> BytesIO:
    cats = list(metrics.expense_categories.items())
    if not cats:
        cats = [("No Data", 1.0)]

    # Collapse small slices into "Other"
    threshold = metrics.total_expenses * 0.03
    major = [(k, v) for k, v in cats if v >= threshold]
    other_total = sum(v for _, v in cats if v < threshold)
    if other_total > 0:
        major.append(("Other", other_total))

    labels  = [k for k, _ in major]
    values  = [v for _, v in major]
    colors  = CATEGORY_PALETTE[: len(labels)]
    total   = sum(values)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("white")

    wedges, texts, autotexts = ax.pie(
        values,
        labels=None,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        wedgeprops=dict(width=0.58, edgecolor="white", linewidth=2),
        pctdistance=0.78,
    )
    for at in autotexts:
        at.set_fontsize(8.5)
        at.set_color("white")
        at.set_fontweight("bold")

    # Centre label
    ax.text(0, 0.06, "Total", ha="center", va="center",
            fontsize=10, color=SLATE)
    ax.text(0, -0.14, f"${total/1e6:.2f}M" if total >= 1e6 else f"${total/1e3:.0f}K",
            ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)

    # Legend
    patches = [mpatches.Patch(color=colors[i], label=f"{labels[i]}  ${values[i]/1e3:.0f}K")
               for i in range(len(labels))]
    ax.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.22),
              ncol=2, frameon=False, fontsize=8.5)

    ax.set_title("Expense Breakdown by Category", fontsize=12,
                 fontweight="bold", color=NAVY, pad=10)
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Chart 3 — Monthly net profit bar
# ---------------------------------------------------------------------------

def monthly_profit_chart(metrics: FinancialMetrics) -> BytesIO:
    months  = sorted(metrics.monthly_profit.keys())
    labels  = _month_labels(months)
    profits = [metrics.monthly_profit[m] for m in months]
    colors  = [GREEN if p >= 0 else CRIMSON for p in profits]

    x = np.arange(len(months))

    fig, ax = plt.subplots(figsize=(7, 4.8))
    fig.patch.set_facecolor("white")

    bars = ax.bar(x, profits, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=0.8, width=0.6)

    ax.axhline(0, color=SLATE, linewidth=1.0, linestyle="--", zorder=2)

    # Value labels on bars
    for bar, val in zip(bars, profits):
        ypos = bar.get_height() if val >= 0 else bar.get_height()
        offset = 3 if val >= 0 else -12
        ax.text(bar.get_x() + bar.get_width() / 2,
                ypos + offset * (abs(val) * 0.001 + 200),
                f"{'+'if val>=0 else ''}${val/1000:.0f}K",
                ha="center", va="bottom" if val >= 0 else "top",
                fontsize=7.5, fontweight="bold",
                color=GREEN if val >= 0 else CRIMSON)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_currency))
    ax.set_ylabel("Net Profit / Loss (USD)", fontsize=10, labelpad=8)
    ax.set_title("Monthly Net Profit / Loss", fontsize=12,
                 fontweight="bold", color=NAVY, pad=12)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Convenience bundle
# ---------------------------------------------------------------------------

def generate_all_charts(metrics: FinancialMetrics) -> Dict[str, BytesIO]:
    return {
        "trend":     revenue_vs_expenses_chart(metrics),
        "breakdown": expense_breakdown_chart(metrics),
        "profit":    monthly_profit_chart(metrics),
    }
