<<<<<<< HEAD
# RAG Financial Intelligence Platform

Upload a CSV of financial transactions and get a board-ready PDF report in seconds — complete with KPI dashboards, charts, anomaly detection, and AI-written narratives grounded in your actual data via **Retrieval-Augmented Generation (RAG)**. Then chat with your data in plain English.

---

## What It Does

Most companies sit on transaction data but lack the time or resources to turn it into meaningful reports. This tool automates the entire pipeline:

1. **Upload** a CSV of transactions (revenue + expenses)
2. **Embed** — every row is vectorised and stored in ChromaDB
3. **KPIs** — 20+ financial metrics calculated automatically
4. **Detect** anomalies (revenue drops, expense spikes, cash-burn warnings)
5. **RAG Report** — each board report section independently retrieves relevant evidence before writing (no hallucination)
6. **PDF** — polished multi-page board-ready report, instantly downloaded
7. **Chat** — ask natural language questions about your data; every answer is cited and grounded

---

## How It Works — Full Pipeline

```
CSV Upload
    │
    ▼
data_processor.py
  ├─ Parse CSV with flexible column name aliases
  ├─ Validate structure and clean data
  ├─ Aggregate transactions by month
  ├─ Calculate 20+ KPIs and growth rates
  └─ Detect 4 types of anomalies
    │
    ▼
vectorstore.py  (ChromaDB + all-MiniLM-L6-v2 embeddings)
  ├─ Headline summary document
  ├─ One document per month (revenue, expenses, profit, growth)
  ├─ One document per expense category
  ├─ One document per revenue category
  ├─ One document per anomaly
  └─ Aggregated transaction groups (month × category × type)
    │
    ├─────────────────────────────────────────┐
    ▼                                         ▼
visualizations.py                       rag_chain.py
  ├─ Revenue vs Expenses trend          ├─ For each of 5 report sections:
  ├─ Expense breakdown donut            │   1. Craft a domain-specific query
  └─ Monthly net profit bar             │   2. Retrieve top-8 relevant chunks
                                        │   3. Inject as grounded context
                                        │   4. Call Llama 3.3 via Groq API
                                        │   5. Collect section text + sources
                                        └─ Returns RAGReportSections
    │                                         │
    └──────────────────┬──────────────────────┘
                       ▼
                pdf_generator.py
                  ├─ Page 1: Cover + KPI dashboard (4 metric cards) + top expense categories
                  ├─ Page 2: Full-width revenue vs expenses trend chart
                  ├─ Page 3: Side-by-side donut + profit bar charts
                  └─ Pages 4+: AI-written narrative (all 5 sections)
                       │
                       ▼
               PDF Download / HTTP Response

rag_qa.py (for the Chat tab)
  ├─ Per question: retrieve top-6 relevant chunks
  ├─ Rolling 4-turn conversation history
  ├─ LLM answers only from retrieved context
  └─ Every answer includes source citations [1], [2]...
```

---

## Features

### Financial KPIs (Auto-Calculated)

| Metric | Description |
|---|---|
| Total Revenue / Expenses | Period totals |
| Net Profit | Revenue minus expenses |
| Profit Margin | Net profit as % of revenue |
| Monthly Burn Rate | Average monthly net cash outflow |
| MoM Growth Rates | Revenue and expense % change each month |
| Revenue CAGR | Annualised compound growth rate |
| Best / Worst Revenue Month | Peak and trough months |
| Expense Category Breakdown | Spend per category as % of total |

### Anomaly Detection

Automatically flags:
- Revenue drops > 10% month-on-month
- Expense spikes > 30% month-on-month
- Months where expenses exceed revenue by > 30%
- Any single expense category dominating > 60% of total spend

### RAG Report Sections (Grounded AI Writing)

Each section retrieves its own evidence before generating text — the LLM is **strictly forbidden** from introducing numbers or claims not in the retrieved context:

1. **Executive Summary** — top-line story, profitability trend, key risk
2. **Financial Performance Review** — monthly dynamics, quarterly turning points, drivers
3. **Key Metrics Analysis** — profit margin, burn rate, concentration, growth consistency
4. **Anomalies & Concerns** — each anomaly explained with likely cause and materiality
5. **Strategic Recommendations** — 3 specific, numbered, data-grounded actions

### Conversational Q&A (Ask Your Data)

After uploading a CSV you can chat with it directly:
- Natural language questions about any aspect of your transactions
- Multi-turn conversation (4-turn rolling history)
- Every answer cites the retrieved source chunks with relevance scores
- Example questions: "Which month had the highest revenue?", "What is the biggest expense category?", "Are there any cash flow concerns?", "Why did expenses spike?"

### Visualizations

Three charts embedded in the PDF and previewed in the UI:
- **Revenue vs. Expenses** — monthly trend line with profit annotations
- **Expense Breakdown** — donut chart by category
- **Net Profit / Loss** — monthly bar chart, color-coded by profitability

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Web UI | Streamlit |
| REST API | FastAPI + uvicorn |
| AI / LLM | Groq + Llama 3.3 70B (`llama-3.3-70b-versatile`) |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Vector Store | ChromaDB (persistent, local) |
| Data Processing | pandas, numpy |
| Visualizations | matplotlib, seaborn |
| PDF Generation | ReportLab, Pillow |
| Config | python-dotenv |

---

## Project Structure

```
finance/
├── api/
│   ├── __init__.py
│   └── main.py              # FastAPI — /ingest, /generate-report, /query, /chat, /health
├── core/
│   ├── __init__.py
│   ├── data_processor.py    # CSV parsing, KPI calculation, anomaly detection
│   ├── vectorstore.py       # ChromaDB ingestion and semantic retrieval
│   ├── rag_chain.py         # RAG report generation (5 sections × retrieve+generate)
│   ├── rag_qa.py            # Conversational multi-turn Q&A engine
│   ├── llm_report.py        # ReportSections dataclass + Groq integration
│   ├── visualizations.py    # matplotlib chart generators (returns PNG buffers)
│   └── pdf_generator.py     # ReportLab PDF assembly
├── frontend/
│   └── app.py               # Streamlit UI — two tabs: Report Generator + Ask Your Data
├── sample_data/
│   └── sample_transactions.csv   # 12 months of realistic SaaS data
├── requirements.txt
└── .env.example
```

---

## Getting Started

### 1. Install Dependencies

```bash
cd finance

# Use the same Python that Streamlit uses (Python 3.12)
/Library/Frameworks/Python.framework/Versions/3.12/bin/pip3 install -r requirements.txt
```

### 2. Configure Your Groq API Key

Get a **free** Groq API key (no credit card required):
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up with Google or GitHub
3. Go to **API Keys** → **Create API Key**

```bash
cp .env.example .env
# Edit .env and paste your key:
# GROQ_API_KEY=gsk_...
```

### 3. Run

**Streamlit UI (recommended):**
```bash
streamlit run frontend/app.py
# Opens at http://localhost:8501
```

**FastAPI backend (for programmatic / API use):**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
# Runs at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

---

## CSV Format

Your CSV needs at minimum these columns (flexible naming supported):

| Column | Accepted Names | Example |
|---|---|---|
| Date | `date`, `transaction_date`, `period`, `month` | `2024-01-15` |
| Amount | `amount`, `value`, `total`, `net` | `95000` |
| Type | `type`, `transaction_type`, `kind`, `flow` | `revenue` or `expense` |
| Category | `category`, `segment`, `department`, `account` | `Engineering` |
| Description | `description`, `desc`, `note`, `memo` | `Enterprise subscription` |

**Example rows:**
```csv
date,description,category,type,amount
2024-01-01,Enterprise subscriptions,Revenue,revenue,95000
2024-01-01,Engineering salaries,Engineering,expense,68000
2024-01-01,AWS infrastructure,Cloud,expense,18500
```

A sample file with 12 months of realistic SaaS data is included at `sample_data/sample_transactions.csv`.

---

## REST API Reference

### `POST /ingest`

Upload a CSV and embed it into the vector store. Returns a `session_id` used for all subsequent calls.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@transactions.csv"
```

```json
{
  "session_id": "a3f9...",
  "period": "January 2024 – December 2024",
  "total_revenue": 1200000,
  "net_profit": 280000,
  "profit_margin": 23.3,
  "anomalies_count": 2,
  "months": 12
}
```

### `POST /generate-report/{session_id}`

Generate the full RAG board report as a PDF for an ingested session.

```bash
curl -X POST http://localhost:8000/generate-report/a3f9... \
  -F "file=@transactions.csv" \
  --output report.pdf
```

### `POST /query/{session_id}`

Ask a single question about the ingested data.

```bash
curl -X POST http://localhost:8000/query/a3f9... \
  -H "Content-Type: application/json" \
  -d '{"question": "Which month had the highest expenses?"}'
```

```json
{
  "answer": "Based on the retrieved data [1], October 2024 had the highest expenses at $142,000...",
  "sources": [{"label": "Monthly Summary — 2024-10", "relevance": 0.94}],
  "session_id": "a3f9..."
}
```

### `POST /chat/{session_id}`

Multi-turn conversational Q&A. Client passes conversation history each call.

```bash
curl -X POST http://localhost:8000/chat/a3f9... \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Why did revenue drop in March?",
    "history": [
      {"role": "user", "content": "What was Q1 revenue?"},
      {"role": "assistant", "content": "Q1 revenue was $285,000..."}
    ]
  }'
```

### `GET /sessions/{session_id}/status`

Check if a session has been ingested and how many documents are embedded.

### `DELETE /sessions/{session_id}`

Remove all vectors for a session.

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "groq_key_configured": true, "version": "2.0.0-rag"}
```

---

## Why RAG Instead of Prompt-Stuffing?

Traditional approaches send the entire dataset to the LLM in one prompt. This project uses RAG instead:

| | Prompt-Stuffing | RAG (this project) |
|---|---|---|
| Context size | Limited by token window | Scales to any dataset size |
| Hallucination risk | High (LLM fills gaps) | Low (only retrieved facts used) |
| Source traceability | None | Every claim cites a chunk |
| Per-section relevance | Same context for all sections | Each section retrieves its own evidence |
| Cost | High (large prompts) | Low (only top-k chunks sent) |

---

## Architecture Notes

- **Stateless pipeline** — no database required beyond the local ChromaDB directory (`.chromadb/`)
- **Session isolation** — each uploaded CSV gets its own ChromaDB collection keyed by a UUID session ID
- **Embedding model** — `all-MiniLM-L6-v2` runs locally (no API key needed for embeddings)
- **LLM** — Llama 3.3 70B via Groq (free tier, fast inference)
- **The LLM is never trusted with raw data** — it only sees pre-retrieved, labelled chunks and is explicitly instructed not to introduce external facts

---

## License

MIT
=======
# fintech-ai
Built an AI-powered financial intelligence platform that transforms raw transaction data into actionable insights using RAG. Features automated KPI analysis, anomaly detection, interactive data chat, and AI-generated, evidence-backed PDF financial reports.
>>>>>>> 38a679f1bfb66165b72a468b7f19f88f89b14300
# AI-fintech-RAG
