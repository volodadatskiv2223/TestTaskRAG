from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    text: str
    embedding: List[float]

class InMemoryVectorStore:
    """
    Minimal in-memory vector store with cosine similarity.

    Notes:
    - Suitable for test assignments and small datasets.
    - Thread-safe for concurrent API calls (basic lock).
    """
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._chunks: List[ChunkRecord] = []

    def add(self, records: List[ChunkRecord]) -> None:
        with self._lock:
            self._chunks.extend(records)

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[ChunkRecord, float]]:
        """
        Returns list of (ChunkRecord, score) sorted by score desc.
        Assumes embeddings are already L2-normalized.
        """
        if not self._chunks:
            return []

        def dot(a: List[float], b: List[float]) -> float:
            # Query embedding might be all zeros
            return sum(x * y for x, y in zip(a, b))

        with self._lock:
            scored = [(rec, dot(query_embedding, rec.embedding)) for rec in self._chunks]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
