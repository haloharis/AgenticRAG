import os
from typing import List

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
import chromadb

from app.utils.config import (
    PDF_DIR,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_pdfs(pdf_dir: str = PDF_DIR):
    loader = PyPDFDirectoryLoader(pdf_dir)
    docs = loader.load()
    print(f"[ingest] Loaded {len(docs)} pages from {pdf_dir}")
    return docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        separators=["\nJUDGMENT\n", "\nHELD\n", "\nFACTS\n", "\n\n", "\n", " "],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingest] Split into {len(chunks)} chunks")
    return chunks


def _collection_exists_and_populated() -> bool:
    try:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        cols = client.list_collections()
        for col in cols:
            if col.name == CHROMA_COLLECTION_NAME and col.count() > 0:
                return True
    except Exception:
        pass
    return False


def embed_and_store(chunks):
    embeddings = OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
    )
    print(f"[ingest] Stored {len(chunks)} chunks in ChromaDB at {CHROMA_PERSIST_DIR}")
    return vectorstore


def ingest_pipeline(force: bool = False) -> dict:
    if not force and _collection_exists_and_populated():
        print("[ingest] Collection already exists. Use force=True to re-ingest.")
        return {"status": "skipped", "reason": "already ingested"}

    if not os.path.isdir(PDF_DIR):
        return {"status": "error", "reason": f"PDF directory not found: {PDF_DIR}"}

    docs = load_pdfs()
    if not docs:
        return {"status": "error", "reason": "No PDF pages loaded"}

    chunks = split_documents(docs)
    embed_and_store(chunks)

    return {
        "status": "success",
        "documents": len(docs),
        "chunks": len(chunks),
        "collection": CHROMA_COLLECTION_NAME,
    }


if __name__ == "__main__":
    result = ingest_pipeline(force=True)
    print(result)
