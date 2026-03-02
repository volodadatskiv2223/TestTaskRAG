from __future__ import annotations

import json
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.settings import settings
from app.services.embedding import HashedEmbedding
from app.services.vector_store import InMemoryVectorStore, ChunkRecord

@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    text: str
    score: float

class RAGService:
    def __init__(self, store: InMemoryVectorStore, embedder: HashedEmbedding) -> None:
        self.store = store
        self.embedder = embedder

    def chunk_text(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        text = text.strip()
        if not text:
            return []
        if chunk_size <= 0:
            return [text]
        overlap = max(0, min(overlap, chunk_size - 1)) if chunk_size > 1 else 0

        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(text):
                break
            start = end - overlap
        return chunks

    def ingest(self, document_id: str, text: str) -> List[ChunkRecord]:
        chunks = self.chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        records: List[ChunkRecord] = []
        for i, ch in enumerate(chunks):
            chunk_id = f"{document_id}:{i}"
            emb = self.embedder.embed(ch)
            records.append(ChunkRecord(chunk_id=chunk_id, document_id=document_id, text=ch, embedding=emb))
        self.store.add(records)
        return records

    def retrieve(self, question: str, top_k: int) -> List[RetrievedChunk]:
        q_emb = self.embedder.embed(question)
        hits = self.store.search(q_emb, top_k=top_k)
        return [RetrievedChunk(chunk_id=r.chunk_id, document_id=r.document_id, text=r.text, score=s) for r, s in hits]

    def _build_prompt(self, question: str, retrieved: List[RetrievedChunk]) -> str:
        context = "\n\n".join(
            [f"[{i+1}] (doc={c.document_id}, chunk={c.chunk_id}, score={c.score:.4f})\n{c.text}"
             for i, c in enumerate(retrieved)]
        )
        return (
            "You are a helpful assistant. Answer the user question using ONLY the provided context.\n"
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

    def _call_openai_chat_completions(self, prompt: str) -> Optional[str]:
        """
        Optional OpenAI call using standard library only.
        Requires OPENAI_API_KEY set.
        """
        if not settings.openai_api_key:
            return None

        url = settings.openai_base_url.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": settings.openai_model,
            "messages": [
                {"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = resp.read().decode("utf-8")
                parsed = json.loads(body)
                return parsed["choices"][0]["message"]["content"]
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, json.JSONDecodeError):
            return None

    def generate_answer(self, question: str, retrieved: List[RetrievedChunk]) -> Tuple[str, dict]:
        """
        If OpenAI key is configured, use the model; otherwise return a deterministic fallback answer.
        """
        prompt = self._build_prompt(question, retrieved)
        llm_answer = self._call_openai_chat_completions(prompt)
        if llm_answer and llm_answer.strip():
            return llm_answer.strip(), {"provider": "openai", "model": settings.openai_model}

        # Fallback: return a concise synthesis from the top chunks (no external dependencies)
        if not retrieved:
            return "I don't know. No documents have been ingested yet.", {"provider": "fallback"}

        # Simple heuristic: return the most relevant chunk + a short note
        top = retrieved[0]
        answer = (
            "Based on the ingested documents, the most relevant information is:\n\n"
            f"{top.text.strip()}\n\n"
            "If you need a more natural-language answer, configure OPENAI_API_KEY."
        )
        return answer, {"provider": "fallback"}
