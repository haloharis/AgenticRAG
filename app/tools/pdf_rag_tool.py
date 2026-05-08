from app.utils.config import RETRIEVER_K


def pdf_rag_tool(query: str, k: int = RETRIEVER_K) -> str:
    from app.vectorstore.retriever import get_retriever

    retriever = get_retriever(k=k)
    docs = retriever.invoke(query)

    if not docs:
        return "No relevant case documents found for your query."

    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        filename = source.replace("\\", "/").split("/")[-1]
        page = doc.metadata.get("page", "?")
        formatted.append(f"[Case: {filename} | Page: {page}]\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(formatted)
