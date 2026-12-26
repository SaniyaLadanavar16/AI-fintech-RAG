"""
Conversational RAG Q&A: lets users ask natural language questions about
their financial data and receive grounded, cited answers.

Features:
  - Multi-turn conversation with rolling history (last 4 turns kept as context)
  - Semantic retrieval per question from ChromaDB
  - Source citation in every answer ([1], [2], etc.)
  - Relevance scores for retrieved chunks
  - Session-scoped — each uploaded CSV gets its own isolated vector space
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from groq import Groq
import chromadb

from .vectorstore import get_collection, retrieve, source_label


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ChatMessage:
    role: str       # "user" | "assistant"
    content: str


@dataclass
class QAAnswer:
    answer: str
    sources: list[dict]         # [{label, content, type, relevance}]
    retrieved_chunks: list[str] # raw chunk texts (for debug / display)


# ---------------------------------------------------------------------------
# Q&A engine
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a financial analyst AI assistant. "
    "A user has uploaded their company's transaction data and you have access to "
    "retrieved chunks of that data below. "
    "Rules you MUST follow:\n"
    "1. Answer ONLY using the retrieved context chunks provided.\n"
    "2. Cite sources using [1], [2], etc. where relevant.\n"
    "3. If the answer cannot be found in the context, say: "
    "'I don't have enough data in the retrieved context to answer that precisely.'\n"
    "4. Be concise, precise, and reference specific numbers.\n"
    "5. Do NOT make up figures, trends, or facts."
)


class FinancialQA:
    """
    Multi-turn conversational Q&A over a session's financial vector store.

    Usage:
        qa = FinancialQA(session_id="abc123")
        answer = qa.ask("Which month had the highest expenses?")
        print(answer.answer)
        for src in answer.sources:
            print(src["label"], "—", src["relevance"])
    """

    def __init__(
        self,
        session_id: str,
        model: str = "llama-3.3-70b-versatile",
        n_chunks: int = 6,
        history_turns: int = 4,
        persist_dir: str = ".chromadb",
    ) -> None:
        self.session_id = session_id
        self.model = model
        self.n_chunks = n_chunks
        self.history_turns = history_turns
        self.persist_dir = persist_dir
        self.history: list[ChatMessage] = []

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. Get a free key at https://console.groq.com "
                "and add it to your .env file."
            )
        self._client = Groq(api_key=api_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, question: str) -> QAAnswer:
        """
        Ask a question about the uploaded financial data.

        Retrieves relevant chunks, builds a grounded prompt including
        recent conversation history, calls the LLM, and returns
        the answer with full source attribution.
        """
        collection = self._get_collection()
        docs, metas, distances = retrieve(collection, question, n_results=self.n_chunks)

        context = self._format_context(docs, metas)
        messages = self._build_messages(question, context)

        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=600,
            temperature=0.2,
            messages=messages,
        )
        answer_text = resp.choices[0].message.content.strip()

        sources = [
            {
                "label": source_label(m),
                "content": d,
                "type": m.get("type"),
                "relevance": round(1.0 - dist, 3),
            }
            for d, m, dist in zip(docs, metas, distances)
        ]

        # Persist to history for multi-turn
        self.history.append(ChatMessage(role="user", content=question))
        self.history.append(ChatMessage(role="assistant", content=answer_text))

        return QAAnswer(
            answer=answer_text,
            sources=sources,
            retrieved_chunks=docs,
        )

    def clear_history(self) -> None:
        """Reset conversation history (start a fresh conversation)."""
        self.history.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_collection(self) -> chromadb.Collection:
        return get_collection(self.session_id, self.persist_dir)

    @staticmethod
    def _format_context(docs: list[str], metas: list[dict]) -> str:
        lines = []
        for i, (doc, meta) in enumerate(zip(docs, metas), 1):
            label = source_label(meta)
            lines.append(f"[{i}] {label}\n{doc}")
        return "\n\n".join(lines)

    def _build_messages(self, question: str, context: str) -> list[dict]:
        messages: list[dict] = [{"role": "system", "content": _SYSTEM_PROMPT}]

        # Rolling conversation history (last N turns)
        recent = self.history[-(self.history_turns * 2):]
        for msg in recent:
            messages.append({"role": msg.role, "content": msg.content})

        # Current question with retrieved context injected
        user_content = (
            f"Question: {question}\n\n"
            f"Retrieved Financial Data:\n{context}\n\n"
            "Answer the question using only the data above. Cite sources [1], [2] etc."
        )
        messages.append({"role": "user", "content": user_content})
        return messages
