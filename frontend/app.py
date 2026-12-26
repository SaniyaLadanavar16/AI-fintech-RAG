"""
Streamlit frontend — RAG Financial Intelligence Platform.

Two tabs:
  1. Report Generator  — upload CSV → RAG board report PDF
  2. Ask Your Data     — conversational Q&A over embedded financial data
"""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.data_processor import load_and_process
from core.visualizations import generate_all_charts
from core.pdf_generator import build_pdf
from core.vectorstore import ingest_to_vectorstore, get_collection
from core.rag_chain import generate_rag_report
from core.rag_qa import FinancialQA

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Financial Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
  html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

  section[data-testid="stSidebar"] { background-color: #1B2A4A; }
  section[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
  section[data-testid="stSidebar"] h1,
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3 { color: #FFFFFF !important; }

  [data-testid="metric-container"] {
    background-color: #EEF3FA;
    border-radius: 8px;
    padding: 12px 16px;
    border-left: 4px solid #2E86AB;
  }

  .report-header {
    background: linear-gradient(135deg, #1B2A4A 0%, #2E86AB 100%);
    color: white; padding: 2.5rem 2rem; border-radius: 12px; margin-bottom: 2rem;
  }
  .report-header h1 { color: white !important; margin: 0; font-size: 2rem; }
  .report-header p  { color: #CBD5E1; margin: 0.5rem 0 0; font-size: 1rem; }

  .rag-badge {
    display:inline-block; background:#D1FAE5; color:#065F46;
    padding:3px 12px; border-radius:20px; font-size:0.78rem;
    font-weight:700; margin-left:8px; vertical-align:middle;
  }

  .source-chip {
    display:inline-block; background:#EFF6FF; color:#1E40AF;
    border:1px solid #BFDBFE; padding:2px 10px; border-radius:12px;
    font-size:0.75rem; margin:2px;
  }
  .source-score { color:#6B7280; font-size:0.72rem; }

  .chat-user {
    background:#EFF6FF; border-left:4px solid #2E86AB;
    padding:10px 14px; border-radius:8px; margin:6px 0;
  }
  .chat-assistant {
    background:#F0FDF4; border-left:4px solid #10B981;
    padding:10px 14px; border-radius:8px; margin:6px 0;
  }

  .anomaly-box {
    background:#FEF3C7; border-left:4px solid #F59E0B;
    padding:12px 16px; border-radius:6px; margin:0.5rem 0;
    font-size:0.9rem; color:#78350F;
  }

  .step-row { display:flex; gap:0.5rem; margin:1rem 0; flex-wrap:wrap; }
  .step-done    { background:#D1FAE5; color:#065F46; border-radius:20px; padding:4px 14px; font-size:0.82rem; font-weight:600; }
  .step-active  { background:#DBEAFE; color:#1E40AF; border-radius:20px; padding:4px 14px; font-size:0.82rem; font-weight:600; }
  .step-pending { background:#F3F4F6; color:#6B7280; border-radius:20px; padding:4px 14px; font-size:0.82rem; font-weight:600; }

  .stDownloadButton > button {
    background: linear-gradient(135deg, #1B2A4A, #2E86AB);
    color: white !important; border:none; border-radius:8px;
    padding:0.75rem 2rem; font-size:1rem; font-weight:600; width:100%; margin-top:1rem;
  }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "qa_engine" not in st.session_state:
    st.session_state.qa_engine = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []   # list of {"role", "content", "sources"}
if "metrics_cache" not in st.session_state:
    st.session_state.metrics_cache = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## RAG Financial Intelligence")
    st.markdown("---")

    st.markdown("### How it works")
    st.markdown("""
1. **Upload** your CSV transactions
2. **Embed** — rows vectorised into ChromaDB
3. **RAG Report** — each section retrieves its own evidence
4. **Ask** — natural language Q&A with source citations
    """)

    st.markdown("---")
    st.markdown("### CSV Format")
    st.markdown("""
Required columns:
- `date` — transaction date
- `type` — `revenue` or `expense`
- `category` — spend / revenue category
- `amount` — transaction value
- `description` *(optional)*
    """)

    if st.session_state.session_id:
        st.markdown("---")
        st.markdown("### Active Session")
        st.code(st.session_state.session_id[:16] + "...", language=None)
        st.markdown('<span class="rag-badge">● EMBEDDED</span>', unsafe_allow_html=True)

        if st.button("Clear Session", use_container_width=True):
            from core.vectorstore import delete_session
            delete_session(st.session_state.session_id)
            st.session_state.session_id = None
            st.session_state.qa_engine = None
            st.session_state.chat_history = []
            st.session_state.metrics_cache = None
            st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="report-header">
  <h1>RAG Financial Intelligence Platform <span class="rag-badge">RAG</span></h1>
  <p>Upload your transaction data — AI retrieves evidence, generates grounded reports, and answers your questions.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_report, tab_qa = st.tabs(["Report Generator", "Ask Your Data"])

# ===========================================================================
# TAB 1 — Report Generator
# ===========================================================================

with tab_report:
    col_upload, col_sample = st.columns([3, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Transactions CSV",
            type=["csv"],
            help="CSV with columns: date, type, category, amount",
            label_visibility="collapsed",
            key="report_upload",
        )

    with col_sample:
        sample_path = Path(__file__).parent.parent / "sample_data" / "sample_transactions.csv"
        if sample_path.exists():
            with open(sample_path, "rb") as f:
                st.download_button(
                    "Download Sample CSV",
                    data=f.read(),
                    file_name="sample_transactions.csv",
                    mime="text/csv",
                )

    if uploaded_file is not None:
        st.markdown("---")

        steps_ph = st.empty()
        progress  = st.progress(0)
        status    = st.empty()

        def render_steps(current: int):
            labels = ["Parse CSV", "Embed Vectors", "Compute Metrics", "RAG Report", "Build PDF"]
            html = '<div class="step-row">'
            for i, label in enumerate(labels):
                if i < current:
                    html += f'<span class="step-done">✓ {label}</span>'
                elif i == current:
                    html += f'<span class="step-active">⟳ {label}</span>'
                else:
                    html += f'<span class="step-pending">{label}</span>'
            html += "</div>"
            steps_ph.markdown(html, unsafe_allow_html=True)

        try:
            # STEP 0 — Parse
            render_steps(0)
            status.info("Parsing CSV and validating data...")
            progress.progress(5)
            csv_content = io.StringIO(uploaded_file.getvalue().decode("utf-8-sig"))
            metrics = load_and_process(csv_content)
            st.session_state.metrics_cache = metrics
            progress.progress(15)

            # STEP 1 — Embed into vector store
            render_steps(1)
            status.info("Embedding transactions into ChromaDB vector store...")
            progress.progress(20)

            import uuid as _uuid
            session_id = _uuid.uuid4().hex
            collection = ingest_to_vectorstore(metrics, session_id)
            st.session_state.session_id = session_id
            st.session_state.qa_engine = FinancialQA(session_id=session_id)
            st.session_state.chat_history = []
            progress.progress(40)

            # STEP 2 — KPI preview
            render_steps(2)
            status.info("Computing financial metrics...")
            progress.progress(45)

            st.markdown("### Key Performance Indicators")
            c1, c2, c3, c4 = st.columns(4)

            def _fmt(val):
                if abs(val) >= 1_000_000:
                    return f"${val/1e6:.2f}M"
                return f"${val/1_000:.0f}K"

            c1.metric("Total Revenue", _fmt(metrics.total_revenue),
                      f"{metrics.avg_revenue_growth:+.1f}% avg MoM")
            c2.metric("Total Expenses", _fmt(metrics.total_expenses))
            c3.metric("Net Profit", _fmt(metrics.net_profit),
                      "Profitable" if metrics.is_profitable else "Cash-negative",
                      delta_color="normal" if metrics.is_profitable else "inverse")
            c4.metric("Profit Margin", f"{metrics.profit_margin:.1f}%",
                      f"CAGR {metrics.revenue_cagr:.1f}%")

            if metrics.anomalies:
                with st.expander(f"{len(metrics.anomalies)} anomal{'y' if len(metrics.anomalies)==1 else 'ies'} detected"):
                    for a in metrics.anomalies:
                        st.markdown(f'<div class="anomaly-box">{a}</div>', unsafe_allow_html=True)

            # Charts preview
            charts = generate_all_charts(metrics)
            st.markdown("### Chart Preview")
            col_c1, col_c2 = st.columns([2, 1])
            with col_c1:
                charts["trend"].seek(0)
                st.image(charts["trend"], caption="Revenue vs. Expenses Trend", use_container_width=True)
            with col_c2:
                charts["breakdown"].seek(0)
                st.image(charts["breakdown"], caption="Expense Breakdown", use_container_width=True)
            col_c3, _ = st.columns([2, 1])
            with col_c3:
                charts["profit"].seek(0)
                st.image(charts["profit"], caption="Monthly Net Profit / Loss", use_container_width=True)

            # STEP 3 — RAG Report
            render_steps(3)
            status.info("Generating RAG report — retrieving context per section (~20s)...")
            progress.progress(60)

            report = generate_rag_report(metrics, collection)
            progress.progress(85)

            if report.executive_summary:
                with st.expander("Executive Summary Preview (RAG-generated)"):
                    st.markdown(report.executive_summary)

            # Show RAG sources for one section as a taste
            if hasattr(report, "sources") and report.sources.get("executive_summary"):
                with st.expander("Retrieved Evidence — Executive Summary"):
                    for src in report.sources["executive_summary"][:4]:
                        score_pct = int(src["relevance"] * 100)
                        st.markdown(
                            f'<span class="source-chip">{src["label"]}</span>'
                            f'<span class="source-score"> {score_pct}% relevance</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption(src["content"])

            # STEP 4 — PDF
            render_steps(4)
            status.info("Building PDF report...")
            progress.progress(90)

            charts = generate_all_charts(metrics)
            pdf_buffer = build_pdf(metrics, report, charts)
            progress.progress(100)

            render_steps(5)
            status.success("RAG Report ready!")

            st.markdown("---")
            st.markdown("### Download Your Report")
            st.markdown(
                "Board-ready PDF generated via RAG — every claim is grounded in retrieved evidence."
            )
            st.download_button(
                label="Download RAG PDF Report",
                data=pdf_buffer.getvalue(),
                file_name=f"rag_report_{metrics.start_date.replace(' ', '_')}"
                          f"_{metrics.end_date.replace(' ', '_')}.pdf",
                mime="application/pdf",
            )

            st.info("Your data is embedded — switch to the **Ask Your Data** tab to chat with it!")

            with st.expander("Monthly Summary Table"):
                months = sorted(metrics.monthly_revenue.keys())
                st.dataframe(pd.DataFrame({
                    "Month": months,
                    "Revenue": [f"${metrics.monthly_revenue[m]:,.0f}" for m in months],
                    "Expenses": [f"${metrics.monthly_expenses[m]:,.0f}" for m in months],
                    "Net Profit": [f"${metrics.monthly_profit[m]:+,.0f}" for m in months],
                    "Margin %": [f"{metrics.monthly_profit_margin[m]:.1f}%" for m in months],
                }), use_container_width=True, hide_index=True)

        except ValueError as e:
            st.error(f"**Data Error:** {e}")
            st.info("Ensure your CSV has: date, type (revenue/expense), category, amount.")
        except EnvironmentError as e:
            st.error(f"**Configuration Error:** {e}")
        except Exception as e:
            st.error(f"**Unexpected Error:** {e}")
            with st.expander("Technical details"):
                import traceback
                st.code(traceback.format_exc())

    else:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#6B7280;">
          <div style="font-size:4rem; margin-bottom:1rem;"></div>
          <h3 style="color:#374151;">Drop your CSV above to start</h3>
          <p>Transactions are embedded into a vector store.<br>
          The AI retrieves evidence for each report section — no hallucination.</p>
        </div>
        """, unsafe_allow_html=True)

# ===========================================================================
# TAB 2 — Conversational RAG Q&A
# ===========================================================================

with tab_qa:
    if st.session_state.session_id is None:
        st.info("Upload and process a CSV in the **Report Generator** tab first to enable Q&A.")
    else:
        st.markdown("### Ask Your Financial Data")
        st.markdown(
            "Ask any question about your uploaded transactions. "
            "Every answer is grounded in retrieved evidence with source citations."
        )

        # Suggested questions
        st.markdown("**Try asking:**")
        example_cols = st.columns(3)
        examples = [
            "Which month had the highest revenue?",
            "What is the biggest expense category?",
            "Are there any cash flow concerns?",
            "Compare Q1 and Q3 performance",
            "Why did expenses spike?",
            "What are the top 3 revenue drivers?",
        ]
        for i, example in enumerate(examples):
            with example_cols[i % 3]:
                if st.button(example, key=f"ex_{i}", use_container_width=True):
                    st.session_state["qa_input_value"] = example
                    st.rerun()

        st.markdown("---")

        # Render conversation history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user"><strong>You</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-assistant"><strong>AI (RAG)</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
                if msg.get("sources"):
                    with st.expander("Retrieved Sources", expanded=False):
                        for src in msg["sources"][:5]:
                            score_pct = int(src.get("relevance", 0) * 100)
                            st.markdown(
                                f'<span class="source-chip">{src["label"]}</span>'
                                f'<span class="source-score"> {score_pct}% relevance</span>',
                                unsafe_allow_html=True,
                            )
                            st.caption(src["content"])

        # Input box
        question = st.text_input(
            "Your question",
            placeholder="e.g. Which category is draining the most cash?",
            label_visibility="collapsed",
            value=st.session_state.get("qa_input_value", ""),
            key="qa_input",
        )
        st.session_state["qa_input_value"] = question

        col_ask, col_clear = st.columns([4, 1])
        with col_ask:
            ask_clicked = st.button("Ask", type="primary", use_container_width=True)
        with col_clear:
            if st.button("Clear", use_container_width=True):
                st.session_state.chat_history = []
                if st.session_state.qa_engine:
                    st.session_state.qa_engine.clear_history()
                st.rerun()

        if ask_clicked and question.strip():
            with st.spinner("Retrieving evidence and generating answer..."):
                try:
                    qa: FinancialQA = st.session_state.qa_engine
                    result = qa.ask(question.strip())

                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": question.strip(),
                        "sources": [],
                    })
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result.answer,
                        "sources": result.sources,
                    })
                    st.session_state["qa_input_value"] = ""
                    st.rerun()

                except EnvironmentError as e:
                    st.error(f"Configuration error: {e}")
                except Exception as e:
                    st.error(f"Q&A error: {e}")
                    with st.expander("Details"):
                        import traceback
                        st.code(traceback.format_exc())
