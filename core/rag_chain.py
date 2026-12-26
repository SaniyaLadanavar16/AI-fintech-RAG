"""
RAG Report Chain: generates each board-report section independently using
retrieval-augmented generation.

Flow per section:
  1. Craft a domain-specific retrieval query
  2. Fetch top-k semantically relevant chunks from ChromaDB
  3. Format retrieved context with source labels
  4. Call Groq LLM with a grounded prompt (no hallucination allowed)
  5. Collect section text + source attribution

The LLM is explicitly instructed to answer ONLY from retrieved context,
making every claim traceable to a specific chunk of financial data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from groq import Groq
import chromadb

from .data_processor import FinancialMetrics
from .llm_report import ReportSections
from .vectorstore import retrieve, source_label


# ---------------------------------------------------------------------------
# Extended return type (adds per-section sources)
# ---------------------------------------------------------------------------

@dataclass
class RAGReportSections(ReportSections):
    """ReportSections extended with per-section source attribution."""
    sources: dict[str, list[dict]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a world-class CFO and strategic financial advisor writing for a Board of Directors. "
    "Your style is that of a McKinsey partner: authoritative, precise, data-driven, forward-looking. "
    "CRITICAL RULE: Base every statement ONLY on the retrieved context chunks provided. "
    "Do NOT introduce numbers, facts, or claims not present in the context. "
    "If the context lacks sufficient detail for a point, acknowledge it briefly and move on. "
    "Avoid jargon; every sentence must add insight."
)


def _format_context(docs: list[str], metas: list[dict]) -> str:
    lines = []
    for i, (doc, meta) in enumerate(zip(docs, metas), 1):
        label = source_label(meta)
        lines.append(f"[{i}] {label}\n{doc}")
    return "\n\n".join(lines)


def _call_llm(client: Groq, model: str, user_prompt: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        max_tokens=900,
        temperature=0.3,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Section definitions
# ---------------------------------------------------------------------------
# Each entry: (section_key, retrieval_query, prompt_template)
# The prompt template receives {period} and {context} via .format()

_SECTION_CONFIGS: list[tuple[str, str, str]] = [
    (
        "executive_summary",
        "total revenue profit margin net profit financial health performance trend overview period",
        """Write a 2–3 paragraph Executive Summary for the Board of Directors covering the period: {period}.

Open with the single most important financial story of the period.
Cover top-line performance, profitability trend, and the one key risk or opportunity the board must focus on.
Conclude with a one-sentence strategic outlook.

RETRIEVED CONTEXT (use ONLY this data):
{context}

Write only the section body — no heading, no preamble.""",
    ),
    (
        "performance_review",
        "monthly revenue expenses growth trend quarterly turning point progression driver MoM",
        """Write a Financial Performance Review covering the period: {period}.

Analyse revenue and expense dynamics across all months. Discuss quarterly progression, turning points, and the drivers behind them. Compare actual performance to implied trajectory. Be specific with numbers from the context.

RETRIEVED CONTEXT (use ONLY this data):
{context}

Write only the section body — no heading, no preamble.""",
    ),
    (
        "metrics_analysis",
        "profit margin burn rate revenue concentration expense structure growth consistency healthy concerning",
        """Write a Key Metrics Analysis section.

Interpret each of the following using the retrieved data:
• Profit margin trend
• Burn rate
• Revenue concentration (category mix)
• Expense structure
• MoM growth consistency

Flag which metrics are healthy, which are concerning, and why.

RETRIEVED CONTEXT (use ONLY this data):
{context}

Write only the section body — no heading, no preamble.""",
    ),
    (
        "anomalies_concerns",
        "anomaly spike drop unusual risk warning concern revenue fell expenses surged concentration",
        """Write an Anomalies & Concerns section.

Address each anomaly in the retrieved data. For each: explain the likely cause, its materiality, and whether it is a one-time event or a structural risk. If no anomalies are present in the context, comment on what to watch in the next period.

RETRIEVED CONTEXT (use ONLY this data):
{context}

Write only the section body — no heading, no preamble.""",
    ),
    (
        "recommendations",
        "recommendation action improvement opportunity risk mitigation strategy growth cost reduction",
        """Write a Strategic Recommendations section.

Provide exactly 3 numbered, specific, actionable recommendations grounded in the retrieved data. Each must:
1. State the action clearly (what to do)
2. Explain the financial rationale (reference specific numbers from the context)
3. Describe the expected outcome if implemented

End with a single closing sentence suitable for a board presentation.

RETRIEVED CONTEXT (use ONLY this data):
{context}

Write only the section body — no heading, no preamble.""",
    ),
]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def generate_rag_report(
    metrics: FinancialMetrics,
    collection: chromadb.Collection,
    model: str = "llama-3.3-70b-versatile",
    n_chunks: int = 8,
) -> RAGReportSections:
    """
    Generate a complete board report using RAG.

    Each section independently retrieves the most relevant financial chunks
    and generates grounded text with full source attribution.

    Args:
        metrics:    Computed financial metrics (used for period label).
        collection: Populated ChromaDB collection for this session.
        model:      Groq model ID.
        n_chunks:   Number of chunks to retrieve per section.

    Returns:
        RAGReportSections with text + sources for every section.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com "
            "and add it to your .env file."
        )

    client = Groq(api_key=api_key)
    period = metrics.period_label

    section_texts: dict[str, str] = {}
    section_sources: dict[str, list[dict]] = {}
    full_parts: list[str] = []

    for key, query, prompt_tpl in _SECTION_CONFIGS:
        docs, metas, distances = retrieve(collection, query, n_results=n_chunks)
        context = _format_context(docs, metas)
        prompt = prompt_tpl.format(period=period, context=context)
        text = _call_llm(client, model, prompt)

        section_texts[key] = text
        section_sources[key] = [
            {
                "label": source_label(m),
                "content": d,
                "type": m.get("type"),
                "relevance": round(1.0 - dist, 3),
            }
            for d, m, dist in zip(docs, metas, distances)
        ]
        full_parts.append(text)

    return RAGReportSections(
        executive_summary=section_texts["executive_summary"],
        performance_review=section_texts["performance_review"],
        metrics_analysis=section_texts["metrics_analysis"],
        anomalies_concerns=section_texts["anomalies_concerns"],
        recommendations=section_texts["recommendations"],
        full_text="\n\n".join(full_parts),
        sources=section_sources,
    )
