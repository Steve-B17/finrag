from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE / ".env", extra="ignore")
    qdrant_url: str = ""      # set for Qdrant Cloud; empty -> local disk mode
    qdrant_api_key: str = ""
    qdrant_path: str = str(BASE / "qdrant_db")
    collection: str = "finrag"
    data_dir: Path = BASE / "data"
    model_cache: str = str(BASE / "models_cache")
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    llm_provider: str = "groq"  # groq | gemini
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    candidates_k: int = 15
    final_k: int = 5
    chunk_chars: int = 1200
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


settings = Settings()