from pydantic import BaseModel
import os

class Settings(BaseModel):
    # Embeddings
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))          # characters
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))    # characters

    # Retrieval
    top_k_default: int = int(os.getenv("TOP_K_DEFAULT", "5"))

    # LLM (optional)
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com")

settings = Settings()
