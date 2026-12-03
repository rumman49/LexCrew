from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path

# Base directory paths
BASE_DIR = Path(__file__).resolve().parents[3]
# The corpus is an external ingestion pipeline's output: data/manifest.json names the current
# chunker_hash, data/chunks/<hash>/chunks.jsonl holds the text, and Chroma holds only vectors + metadata.
DEFAULT_CORPUS_DIR = str(BASE_DIR / "data")
DEFAULT_CHROMA_DIR = str(BASE_DIR / "data" / "indexes" / "full" / "chroma")


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env file."""
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parents[2] / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Providers
    GROQ_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    OLLAMA_KEEP_ALIVE: str = "30m"   # keep the model loaded between requests
    OLLAMA_NUM_PREDICT: int = 450    # cap on generated tokens per answer
    DEFAULT_LLM_PROVIDER: str = "ollama"
    # Comma-separated providers to try if the selected one fails, e.g. "gemini,ollama".
    # Empty (default) means no fallback: only the selected provider is used.
    LLM_FALLBACK_PROVIDERS: str = ""

    # Comma-separated origins allowed to call the API from a browser.
    # Empty (default) means same-origin only, which is what the bundled UI needs.
    CORS_ORIGINS: str = ""

    # Retrieval: reranked provisions scoring below this are treated as "no match".
    # Off-topic queries score ~0.0000-0.0004; weak real matches start around 0.3.
    RETRIEVAL_MIN_SCORE: float = 0.05

    # Groq: retries for rate limits (429) and connection errors, and per-request timeout in seconds.
    GROQ_MAX_RETRIES: int = 4
    GROQ_TIMEOUT_SECONDS: float = 60.0
    # Long multi-part legal answers (with quotes and source tags) need more than 800 tokens.
    GROQ_MAX_TOKENS: int = 1600


    # LangSmith Tracing
    LANGCHAIN_TRACING_V2: str = "false"
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "legal-rag-studio"

    # MySQL Database
    MYSQL_HOST: str = "localhost"
    MYSQL_PORT: int = 3306
    MYSQL_USER: str = "root"
    MYSQL_PASSWORD: str = "1234"
    MYSQL_DATABASE: str = "legal_rag_db_v4"

    # ChromaDB & Embeddings
    CORPUS_DIRECTORY: str = DEFAULT_CORPUS_DIR
    CHROMA_PERSIST_DIRECTORY: str = DEFAULT_CHROMA_DIR
    CHROMA_COLLECTION_NAME: str = "chunks"
    # Must match the model that built the index (data/embeddings/*/meta.json). e5 expects these
    # prefixes; the index was embedded as "passage: {heading_context}\n{text}", normalized.
    EMBEDDING_MODEL_NAME: str = "intfloat/multilingual-e5-base"
    EMBEDDING_QUERY_PREFIX: str = "query: "
    EMBEDDING_PASSAGE_PREFIX: str = "passage: "
    LOCAL_MODELS_DIRECTORY: str = str(BASE_DIR / "data" / "models")
    LOCAL_CACHE_DIRECTORY: str = str(BASE_DIR / "data" / "cache")
    
    # Tavli API
    TAVILY_API_KEY: str = Field(default="", env="TAVILY_API_KEY")

    @property
    def mysql_url(self) -> str:
        """Constructs MySQL SQLAlchemy connection URL."""
        return f"mysql+pymysql://{self.MYSQL_USER}:{self.MYSQL_PASSWORD}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"

    @property
    def chroma_persist_path(self) -> Path:
        """Ensures ChromaDB persistence directory is always absolute relative to BASE_DIR."""
        p = Path(self.CHROMA_PERSIST_DIRECTORY)
        if not p.is_absolute():
            return (BASE_DIR / p).resolve()
        return p.resolve()

    @property
    def corpus_path(self) -> Path:
        p = Path(self.CORPUS_DIRECTORY)
        return (p if p.is_absolute() else BASE_DIR / p).resolve()


settings = Settings()
