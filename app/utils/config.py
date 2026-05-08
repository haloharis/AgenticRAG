import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION_NAME: str = "judgements"

PDF_DIR: str = os.getenv("PDF_DIR", "./Data/judgementpdfs")

CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200
RETRIEVER_K: int = 5
