from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from app.utils.config import (
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    RETRIEVER_K,
)

_vectorstore_cache = None
_retriever_cache = None


def get_vectorstore() -> Chroma:
    global _vectorstore_cache
    if _vectorstore_cache is None:
        embeddings = OllamaEmbeddings(
            model=OLLAMA_EMBED_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
        _vectorstore_cache = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings,
            collection_name=CHROMA_COLLECTION_NAME,
        )
    return _vectorstore_cache


def get_retriever(k: int = RETRIEVER_K):
    global _retriever_cache
    if _retriever_cache is None:
        vs = get_vectorstore()
        _retriever_cache = vs.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )
    return _retriever_cache


def get_collection_count() -> int:
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        cols = client.list_collections()
        for col in cols:
            if col.name == CHROMA_COLLECTION_NAME:
                return col.count()
    except Exception:
        pass
    return 0
