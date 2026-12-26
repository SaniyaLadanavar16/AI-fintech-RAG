"""
LLM report generator: formats financial metrics into a structured prompt and
calls the Groq API to produce a board-level financial narrative.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from groq import Groq

from .data_processor import FinancialMetrics


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------

@dataclass
class ReportSections:
    executive_summary: str
    performance_review: str
    metrics_analysis: str
    anomalies_concerns: str
    recommendations: str
    full_text: str          # complete concatenated report


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_prompt(metrics: FinancialMetrics) -> str:
    # Monthly revenue table
    rev_rows = "\n".join(
        f"  {m}: ${v:>12,.0f}  |  Expenses: ${metrics.monthly_expenses.get(m, 0):>12,.0f}  "
        f"|  Net: ${metrics.monthly_profit.get(m, 0):>+12,.0f}  "
        f"|  Margin: {metrics.monthly_profit_margin.get(m, 0):>+6.1f}%"
        for m, v in sorted(metrics.monthly_revenue.items())
    )

    # MoM growth
    growth_rows = "\n".join(
        f"  {m}: Revenue {v:+.1f}%  |  Expenses {metrics.expense_growth_mom.get(m, 0):+.1f}%"
        for m, v in sorted(metrics.revenue_growth_mom.items())
    )

    # Expense categories
    exp_cat_rows = "\n".join(
        f"  {cat}: ${val:,.0f}  ({val / metrics.total_expenses * 100:.1f}%)"
        for cat, val in list(metrics.expense_categories.items())[:8]
    )

    # Revenue categories
    rev_cat_rows = "\n".join(
        f"  {cat}: ${val:,.0f}  ({val / metrics.total_revenue * 100:.1f}%)"
        for cat, val in list(metrics.revenue_categories.items())[:5]
    )

    # Anomalies
    anomaly_text = (
        "\n".join(f"  • {a}" for a in metrics.anomalies)
        if metrics.anomalies
        else "  No significant anomalies detected."
    )

    prompt = f"""You are a world-class CFO and strategic financial advisor. \
You are preparing a formal financial health report for presentation to the Board of Directors. \
Your writing style is that of a McKinsey partner: authoritative, precise, data-driven, and forward-looking. \
Avoid jargon; every sentence must add insight.

─────────────────────────────────────────────
FINANCIAL DATA PACKAGE
─────────────────────────────────────────────
Period:              {metrics.period_label}
Reporting Months:    {metrics.period_months}

HEADLINE METRICS
  Total Revenue:     ${metrics.total_revenue:,.0f}
  Total Expenses:    ${metrics.total_expenses:,.0f}
  Net Profit / Loss: ${metrics.net_profit:+,.0f}
  Profit Margin:     {metrics.profit_margin:.1f}%
  Avg Monthly Revenue:   ${metrics.avg_monthly_revenue:,.0f}
  Avg Monthly Expenses:  ${metrics.avg_monthly_expenses:,.0f}
  Monthly Burn Rate: ${metrics.monthly_burn_rate:,.0f}  {"(company is net profitable)" if metrics.is_profitable else "(company is net cash-negative)"}
  Revenue CAGR (annualised): {metrics.revenue_cagr:.1f}%
  Avg MoM Revenue Growth:    {metrics.avg_revenue_growth:.1f}%

BEST REVENUE MONTH:  {metrics.best_revenue_month[0]}  (${metrics.best_revenue_month[1]:,.0f})
WORST REVENUE MONTH: {metrics.worst_revenue_month[0]}  (${metrics.worst_revenue_month[1]:,.0f})

MONTHLY PERFORMANCE
{rev_rows}

MONTH-ON-MONTH GROWTH
{growth_rows}

EXPENSE BREAKDOWN BY CATEGORY
{exp_cat_rows}

REVENUE BREAKDOWN BY CATEGORY
{rev_cat_rows}

DETECTED ANOMALIES
{anomaly_text}
─────────────────────────────────────────────

Write a complete, board-ready Financial Health Report with the following sections. \
Use professional headings exactly as shown. Each section must be substantive — \
no filler, no hedging. Ground every claim in the data above.

## EXECUTIVE SUMMARY
Two to three paragraphs. Open with the single most important financial story of this period. \
Cover top-line performance, profitability trend, and the one key risk or opportunity the board \
must focus on. Conclude with a one-sentence strategic outlook.

## FINANCIAL PERFORMANCE REVIEW
A thorough analysis of revenue and expense dynamics across the period. Discuss quarterly \
progression, turning points, and the drivers behind them. Compare actual performance to \
implied trajectory. Be specific with numbers.

## KEY METRICS ANALYSIS
Interpret each of the following in plain English, explaining what it means for the business: \
profit margin trend, burn rate, revenue concentration, expense structure, and MoM growth \
consistency. Flag which metrics are healthy, which are concerning, and why.

## ANOMALIES & CONCERNS
Directly address each detected anomaly. Explain the likely cause, its materiality, and \
whether it is a one-time event or a structural risk. If no anomalies were detected, \
comment on what to watch in the next period.

## STRATEGIC RECOMMENDATIONS
Provide exactly 3 specific, actionable recommendations. Each recommendation must:
  1. State the action clearly (what to do)
  2. Explain the financial rationale (why it matters, referencing the data)
  3. Describe the expected outcome if implemented

Number them 1, 2, 3. Be concrete — avoid generic advice.

End with a one-line closing statement suitable for a board presentation."""

    return prompt


# ---------------------------------------------------------------------------
# Section parser
# ---------------------------------------------------------------------------

def _parse_sections(text: str) -> ReportSections:
    """Split the LLM output into named sections."""
    import re

    section_markers = [
        ("executive_summary",   r"##\s*EXECUTIVE SUMMARY"),
        ("performance_review",  r"##\s*FINANCIAL PERFORMANCE REVIEW"),
        ("metrics_analysis",    r"##\s*KEY METRICS ANALYSIS"),
        ("anomalies_concerns",  r"##\s*ANOMALIES & CONCERNS"),
        ("recommendations",     r"##\s*STRATEGIC RECOMMENDATIONS"),
    ]

    sections: dict[str, str] = {}
    positions = []

    for name, pattern in section_markers:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            positions.append((m.start(), m.end(), name))

    positions.sort()

    for i, (start, end, name) in enumerate(positions):
        next_start = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        sections[name] = text[end:next_start].strip()

    return ReportSections(
        executive_summary=sections.get("executive_summary", ""),
        performance_review=sections.get("performance_review", ""),
        metrics_analysis=sections.get("metrics_analysis", ""),
        anomalies_concerns=sections.get("anomalies_concerns", ""),
        recommendations=sections.get("recommendations", ""),
        full_text=text,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def generate_report(metrics: FinancialMetrics, model: str = "llama-3.3-70b-versatile") -> ReportSections:
    """Call the Groq API and return the structured report."""

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY environment variable is not set. "
            "Get a free key at https://console.groq.com and add it to your .env file."
        )

    client = Groq(api_key=api_key)
    prompt = _build_prompt(metrics)

    message = client.chat.completions.create(
        model=model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    raw_text = message.choices[0].message.content
    return _parse_sections(raw_text)
