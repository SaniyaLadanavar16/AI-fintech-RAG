"""
FastAPI service — RAG-powered AI financial analysis platform.

Endpoints
---------
POST /ingest
    Upload a CSV, compute metrics, embed into ChromaDB.
    Returns session_id for subsequent queries.

POST /generate-report/{session_id}
    Generate a full RAG board report for an ingested session.
    Returns application/pdf.

POST /query/{session_id}
    Ask a single natural language question about the session's data.
    Returns JSON { answer, sources }.

POST /chat/{session_id}
    Multi-turn conversational Q&A (stateless per-call — history passed by client).
    Returns JSON { answer, sources }.

GET /sessions/{session_id}/status
    Check whether a session has been ingested.

DELETE /sessions/{session_id}
    Remove all vectors for a session.

GET /health
    Service health check.
"""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

load_dotenv()

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.data_processor import load_and_process
from core.visualizations import generate_all_charts
from core.pdf_generator import build_pdf
from core.vectorstore import ingest_to_vectorstore, get_collection, delete_session
from core.rag_chain import generate_rag_report
from core.rag_qa import FinancialQA

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAG Financial Intelligence Platform",
    description=(
        "Upload financial transaction CSVs, embed them into a vector store, "
        "generate board-ready RAG reports, and ask natural language questions "
        "about your data — all grounded in retrieved evidence."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str

class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []   # [{"role": "user"|"assistant", "content": "..."}]

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    session_id: str

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_csv(file: UploadFile) -> io.StringIO:
    if not (
        (file.content_type or "").startswith("text/")
        or (file.filename or "").lower().endswith(".csv")
    ):
        raise HTTPException(400, "Only CSV files are accepted.")
    try:
        raw = file.file.read()
        return io.StringIO(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise HTTPException(400, "Could not decode file as UTF-8.")

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return JSONResponse({
        "status": "ok",
        "groq_key_configured": bool(os.environ.get("GROQ_API_KEY")),
        "version": "2.0.0-rag",
    })


@app.post("/ingest", summary="Ingest CSV into vector store")
async def ingest(
    file: UploadFile = File(..., description="CSV with columns: date, type, category, amount"),
):
    """
    Parse a financial CSV, compute metrics, and embed all data into ChromaDB.
    Returns a session_id that is required for all subsequent endpoints.
    """
    csv_buffer = _read_csv(file)

    try:
        metrics = load_and_process(csv_buffer)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Data processing error: {exc}")

    session_id = uuid.uuid4().hex

    try:
        ingest_to_vectorstore(metrics, session_id)
    except Exception as exc:
        raise HTTPException(500, f"Vector store ingestion error: {exc}")

    return JSONResponse({
        "session_id": session_id,
        "period": metrics.period_label,
        "total_revenue": metrics.total_revenue,
        "total_expenses": metrics.total_expenses,
        "net_profit": metrics.net_profit,
        "profit_margin": round(metrics.profit_margin, 2),
        "anomalies_count": len(metrics.anomalies),
        "months": metrics.period_months,
        "message": "Data ingested and embedded. Use session_id for queries.",
    })


@app.post(
    "/generate-report/{session_id}",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}, "description": "RAG PDF report"}},
    summary="Generate RAG board report as PDF",
)
async def generate_report_endpoint(
    session_id: str,
    file: UploadFile = File(..., description="Same CSV used during /ingest"),
):
    """
    Generates a full board-ready PDF report using RAG.
    Each section retrieves relevant chunks before generating text.
    """
    csv_buffer = _read_csv(file)

    try:
        metrics = load_and_process(csv_buffer)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Data processing error: {exc}")

    try:
        collection = get_collection(session_id)
    except Exception as exc:
        raise HTTPException(404, f"Session not found. Run /ingest first. ({exc})")

    try:
        charts = generate_all_charts(metrics)
    except Exception as exc:
        raise HTTPException(500, f"Chart generation error: {exc}")

    try:
        report = generate_rag_report(metrics, collection)
    except EnvironmentError as exc:
        raise HTTPException(500, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"RAG report generation error: {exc}")

    try:
        charts = generate_all_charts(metrics)  # regenerate for PDF
        pdf_buffer = build_pdf(metrics, report, charts)
    except Exception as exc:
        raise HTTPException(500, f"PDF generation error: {exc}")

    return Response(
        content=pdf_buffer.read(),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="rag_financial_report.pdf"'},
    )


@app.post(
    "/query/{session_id}",
    response_model=QueryResponse,
    summary="Single-turn RAG Q&A",
)
async def query(session_id: str, body: QueryRequest):
    """
    Ask a single natural language question about an ingested dataset.
    Returns a grounded answer with source citations.
    """
    try:
        qa = FinancialQA(session_id=session_id)
        result = qa.ask(body.question)
    except EnvironmentError as exc:
        raise HTTPException(500, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Q&A error: {exc}")

    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        session_id=session_id,
    )


@app.post(
    "/chat/{session_id}",
    response_model=QueryResponse,
    summary="Multi-turn conversational RAG Q&A",
)
async def chat(session_id: str, body: ChatRequest):
    """
    Stateless multi-turn Q&A — client sends conversation history,
    server retrieves context and generates the next grounded response.
    """
    try:
        qa = FinancialQA(session_id=session_id)
        # Replay client-provided history so the LLM has conversation context
        from core.rag_qa import ChatMessage
        for msg in body.history:
            qa.history.append(ChatMessage(role=msg["role"], content=msg["content"]))
        result = qa.ask(body.question)
    except EnvironmentError as exc:
        raise HTTPException(500, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Chat error: {exc}")

    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        session_id=session_id,
    )


@app.get("/sessions/{session_id}/status", summary="Check session status")
async def session_status(session_id: str):
    try:
        col = get_collection(session_id)
        count = col.count()
    except Exception:
        raise HTTPException(404, "Session not found. Run /ingest first.")
    return JSONResponse({"session_id": session_id, "document_count": count, "ready": count > 0})


@app.delete("/sessions/{session_id}", summary="Delete session vectors")
async def delete_session_endpoint(session_id: str):
    delete_session(session_id)
    return JSONResponse({"session_id": session_id, "deleted": True})


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
