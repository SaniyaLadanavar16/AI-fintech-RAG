"""
RAG Vector Store: converts FinancialMetrics into embeddable documents
and stores them in ChromaDB for semantic retrieval.

Document types ingested:
  - headline      : overall period summary
  - monthly_summary : one doc per month (revenue, expenses, profit, growth)
  - expense_category: one doc per expense category
  - revenue_category: one doc per revenue category
  - anomaly        : one doc per detected anomaly
  - transaction_group: aggregated transactions per (month, category, type)
"""

from __future__ import annotations

import hashlib
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from .data_processor import FinancialMetrics

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBED_MODEL = "all-MiniLM-L6-v2"
PERSIST_DIR = ".chromadb"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_client(persist_dir: str = PERSIST_DIR) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=persist_dir)


def _get_or_create_collection(
    session_id: str,
    persist_dir: str = PERSIST_DIR,
) -> chromadb.Collection:
    client = _make_client(persist_dir)
    ef = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    return client.get_or_create_collection(
        name=f"finance_{session_id}",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def _safe_id(base: str) -> str:
    """Produce a ChromaDB-safe document ID (no special chars, max 64 chars)."""
    return hashlib.md5(base.encode()).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def ingest_to_vectorstore(
    metrics: FinancialMetrics,
    session_id: str,
    persist_dir: str = PERSIST_DIR,
) -> chromadb.Collection:
    """
    Converts a FinancialMetrics object into semantic documents and upserts
    them into a ChromaDB collection keyed by session_id.

    Returns the populated collection (ready for querying).
    """
    collection = _get_or_create_collection(session_id, persist_dir)

    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    # ------------------------------------------------------------------
    # 1. Headline summary (single document for broad overview queries)
    # ------------------------------------------------------------------
    headline = (
        f"Financial summary for period {metrics.period_label} "
        f"({metrics.period_months} months). "
        f"Total revenue: ${metrics.total_revenue:,.0f}. "
        f"Total expenses: ${metrics.total_expenses:,.0f}. "
        f"Net profit: ${metrics.net_profit:+,.0f}. "
        f"Profit margin: {metrics.profit_margin:.1f}%. "
        f"Monthly burn rate: ${metrics.monthly_burn_rate:,.0f}. "
        f"Company is {'profitable' if metrics.is_profitable else 'cash-negative'}. "
        f"Revenue CAGR (annualised): {metrics.revenue_cagr:.1f}%. "
        f"Average MoM revenue growth: {metrics.avg_revenue_growth:.1f}%. "
        f"Average monthly revenue: ${metrics.avg_monthly_revenue:,.0f}. "
        f"Average monthly expenses: ${metrics.avg_monthly_expenses:,.0f}. "
        f"Best revenue month: {metrics.best_revenue_month[0]} "
        f"(${metrics.best_revenue_month[1]:,.0f}). "
        f"Worst revenue month: {metrics.worst_revenue_month[0]} "
        f"(${metrics.worst_revenue_month[1]:,.0f})."
    )
    documents.append(headline)
    metadatas.append({"type": "headline", "session": session_id})
    ids.append(_safe_id(f"{session_id}_headline"))

    # ------------------------------------------------------------------
    # 2. Monthly performance (one document per month)
    # ------------------------------------------------------------------
    for month in sorted(metrics.monthly_revenue.keys()):
        rev = metrics.monthly_revenue[month]
        exp = metrics.monthly_expenses[month]
        profit = metrics.monthly_profit[month]
        margin = metrics.monthly_profit_margin.get(month, 0.0)
        rev_growth = metrics.revenue_growth_mom.get(month, 0.0)
        exp_growth = metrics.expense_growth_mom.get(month, 0.0)

        doc = (
            f"Month: {month}. "
            f"Revenue: ${rev:,.0f}. "
            f"Expenses: ${exp:,.0f}. "
            f"Net profit: ${profit:+,.0f}. "
            f"Profit margin: {margin:.1f}%. "
            f"Revenue MoM growth: {rev_growth:+.1f}%. "
            f"Expense MoM growth: {exp_growth:+.1f}%. "
            f"{'Revenue exceeded expenses — profitable month.' if profit >= 0 else 'Expenses exceeded revenue — unprofitable month.'}"
        )
        documents.append(doc)
        metadatas.append({
            "type": "monthly_summary",
            "month": month,
            "revenue": rev,
            "expenses": exp,
            "profit": profit,
            "margin": margin,
            "session": session_id,
        })
        ids.append(_safe_id(f"{session_id}_month_{month}"))

    # ------------------------------------------------------------------
    # 3. Expense categories
    # ------------------------------------------------------------------
    for cat, val in metrics.expense_categories.items():
        pct = (val / metrics.total_expenses * 100) if metrics.total_expenses > 0 else 0.0
        doc = (
            f"Expense category '{cat}': total ${val:,.0f}, "
            f"representing {pct:.1f}% of all expenses."
        )
        documents.append(doc)
        metadatas.append({
            "type": "expense_category",
            "category": cat,
            "amount": val,
            "percentage": pct,
            "session": session_id,
        })
        ids.append(_safe_id(f"{session_id}_expcat_{cat}"))

    # ------------------------------------------------------------------
    # 4. Revenue categories
    # ------------------------------------------------------------------
    for cat, val in metrics.revenue_categories.items():
        pct = (val / metrics.total_revenue * 100) if metrics.total_revenue > 0 else 0.0
        doc = (
            f"Revenue category '{cat}': total ${val:,.0f}, "
            f"representing {pct:.1f}% of all revenue."
        )
        documents.append(doc)
        metadatas.append({
            "type": "revenue_category",
            "category": cat,
            "amount": val,
            "percentage": pct,
            "session": session_id,
        })
        ids.append(_safe_id(f"{session_id}_revcat_{cat}"))

    # ------------------------------------------------------------------
    # 5. Anomalies
    # ------------------------------------------------------------------
    if metrics.anomalies:
        for i, anomaly in enumerate(metrics.anomalies):
            doc = f"Financial anomaly detected: {anomaly}"
            documents.append(doc)
            metadatas.append({
                "type": "anomaly",
                "index": i,
                "session": session_id,
            })
            ids.append(_safe_id(f"{session_id}_anomaly_{i}"))
    else:
        # Store a "no anomalies" doc so retrieval still finds something
        doc = "No significant financial anomalies were detected in this period."
        documents.append(doc)
        metadatas.append({"type": "anomaly", "index": 0, "session": session_id})
        ids.append(_safe_id(f"{session_id}_anomaly_none"))

    # ------------------------------------------------------------------
    # 6. Transaction groups (month × category × type) from raw_df
    # ------------------------------------------------------------------
    if not metrics.raw_df.empty:
        df = metrics.raw_df
        amount_col: Optional[str] = next(
            (c for c in df.columns if c.lower() in {"amount", "value", "total", "net", "price"}),
            None,
        )
        if (
            amount_col
            and "_category" in df.columns
            and "_month" in df.columns
            and "_is_revenue" in df.columns
        ):
            grouped = (
                df.groupby(["_month", "_category", "_is_revenue"])[amount_col]
                .agg(["sum", "count"])
                .reset_index()
            )
            for _, row in grouped.iterrows():
                txn_type = "revenue" if row["_is_revenue"] else "expense"
                month_str = str(row["_month"])
                cat_str = str(row["_category"])
                doc = (
                    f"In {month_str}, category '{cat_str}' had "
                    f"{int(row['count'])} {txn_type} transaction(s) "
                    f"totalling ${row['sum']:,.0f}."
                )
                documents.append(doc)
                metadatas.append({
                    "type": "transaction_group",
                    "month": month_str,
                    "category": cat_str,
                    "is_revenue": bool(row["_is_revenue"]),
                    "amount": float(row["sum"]),
                    "count": int(row["count"]),
                    "session": session_id,
                })
                ids.append(_safe_id(f"{session_id}_txn_{month_str}_{cat_str}_{txn_type}"))

    # ------------------------------------------------------------------
    # Upsert everything into ChromaDB
    # ------------------------------------------------------------------
    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
    return collection


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def get_collection(
    session_id: str,
    persist_dir: str = PERSIST_DIR,
) -> chromadb.Collection:
    """Load an existing collection for a session."""
    return _get_or_create_collection(session_id, persist_dir)


def retrieve(
    collection: chromadb.Collection,
    query: str,
    n_results: int = 6,
) -> tuple[list[str], list[dict], list[float]]:
    """
    Semantic search over the collection.

    Returns (documents, metadatas, distances) — all parallel lists.
    Distance is cosine distance (lower = more similar).
    """
    n = min(n_results, collection.count())
    if n == 0:
        return [], [], []

    results = collection.query(
        query_texts=[query],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )
    return (
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )


def delete_session(session_id: str, persist_dir: str = PERSIST_DIR) -> None:
    """Remove all vectors for a session (cleanup)."""
    try:
        client = _make_client(persist_dir)
        client.delete_collection(f"finance_{session_id}")
    except Exception:
        pass


def source_label(meta: dict) -> str:
    """Human-readable label for a retrieved chunk's metadata."""
    t = meta.get("type", "")
    if t == "monthly_summary":
        return f"Monthly Summary — {meta.get('month')}"
    if t == "expense_category":
        return f"Expense Category: {meta.get('category')}"
    if t == "revenue_category":
        return f"Revenue Category: {meta.get('category')}"
    if t == "anomaly":
        return "Anomaly Detection"
    if t == "transaction_group":
        return f"Transactions — {meta.get('month')}, {meta.get('category')}"
    if t == "headline":
        return "Financial Summary"
    return "Financial Data"
