from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from typing import List, Union
import uuid

from app.schemas import (
    DocumentsRequest, DocumentsResponse,
    AskRequest, AskResponse, Source, DocumentIn
)
from app.settings import settings
from app.services.embedding import HashedEmbedding
from app.services.vector_store import InMemoryVectorStore
from app.services.rag import RAGService

router = APIRouter()

# Simple singletons for this demo. In real apps, use proper DI / lifecycle.
_store = InMemoryVectorStore()
_embedder = HashedEmbedding(dim=settings.embedding_dim)
_rag = RAGService(store=_store, embedder=_embedder)

def get_rag() -> RAGService:
    return _rag

@router.post("/documents", response_model=DocumentsResponse)
async def ingest_documents(payload: DocumentsRequest, rag: RAGService = Depends(get_rag)) -> DocumentsResponse:
    ingested_docs = 0
    ingested_chunks = 0

    for item in payload.documents:
        if isinstance(item, str):
            doc_id = str(uuid.uuid4())
            text = item
        else:
            # Pydantic Union parsing may give dict; normalize
            if isinstance(item, dict):
                di = DocumentIn(**item)
                doc_id = di.id or str(uuid.uuid4())
                text = di.text
            else:
                doc_id = item.id or str(uuid.uuid4())
                text = item.text

        records = rag.ingest(document_id=doc_id, text=text)
        ingested_docs += 1
        ingested_chunks += len(records)

    return DocumentsResponse(ingested_documents=ingested_docs, ingested_chunks=ingested_chunks)

@router.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest, rag: RAGService = Depends(get_rag)) -> AskResponse:
    top_k = payload.top_k or settings.top_k_default
    retrieved = rag.retrieve(payload.question, top_k=top_k)

    answer, meta = rag.generate_answer(payload.question, retrieved)

    sources = [
        Source(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            score=float(c.score),
            text=c.text,
        )
        for c in retrieved
    ]

    return AskResponse(answer=answer, sources=sources, meta=meta)
