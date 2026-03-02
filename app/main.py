from __future__ import annotations

from fastapi import FastAPI
from app.api import router as api_router

app = FastAPI(title="AI-powered Q&A Service (RAG)", version="1.0.0")

app.include_router(api_router)

@app.get("/health")
async def health():
    return {"status": "ok"}
