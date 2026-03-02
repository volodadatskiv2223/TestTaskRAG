from pydantic import BaseModel, Field
from typing import Any, List, Optional, Union, Dict

class DocumentIn(BaseModel):
    id: Optional[str] = Field(default=None, description="Optional document id")
    text: str = Field(..., min_length=1)

class DocumentsRequest(BaseModel):
    documents: List[Union[str, DocumentIn]] = Field(..., min_length=1)

class DocumentsResponse(BaseModel):
    ingested_documents: int
    ingested_chunks: int

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)

class Source(BaseModel):
    chunk_id: str
    document_id: str
    score: float
    text: str

class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    meta: Dict[str, Any] = Field(default_factory=dict)
