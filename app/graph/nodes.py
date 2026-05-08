from langchain_ollama import ChatOllama

from app.graph.state import AgentState
from app.utils.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.utils.prompts import ROUTER_PROMPT, SYNTHESIZE_PROMPT

# Keywords for fast pre-filter routing — avoids burning LLM tokens on clear-cut cases
_LEGAL_KEYWORDS = {
    "judgment", "judgement", "case", "court", "verdict", "conviction", "acquittal",
    "robbery", "murder", "theft", "bail", "appeal", "petition", "crl", "cpla",
    "criminal", "civil", "sentence", "accused", "appellant", "respondent",
    "pakistan penal code", "ppc", "crpc", "high court", "supreme court",
}

_WEB_KEYWORDS = {
    "news", "today", "latest", "current", "recently", "now", "update",
    "president", "prime minister", "pm ", "government", "election",
    "2024", "2025", "2026", "stock", "weather", "score",
}


def _keyword_route(query: str) -> str | None:
    lower = query.lower()
    if any(k in lower for k in _LEGAL_KEYWORDS):
        return "pdf_rag"
    if any(k in lower for k in _WEB_KEYWORDS):
        return "web_search"
    return None


def router_node(state: AgentState) -> dict:
    query = state["query"]

    fast_route = _keyword_route(query)
    if fast_route:
        return {"route": fast_route, "tool_used": fast_route}

    try:
        llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.1,
            num_ctx=2048,
        )
        prompt = ROUTER_PROMPT.format(query=query)
        response = llm.invoke(prompt)
        raw = response.content.strip().lower()

        for label in ("pdf_rag", "web_search", "direct"):
            if label in raw:
                return {"route": label, "tool_used": label}

    except Exception:
        pass

    return {"route": "direct", "tool_used": "direct"}


def direct_answer_node(state: AgentState) -> dict:
    from app.tools.direct_answer_tool import direct_answer_tool
    try:
        answer = direct_answer_tool(state["query"])
        return {"answer": answer, "tool_used": "Direct Answer"}
    except Exception as e:
        return {
            "answer": f"Could not generate a direct answer: {e}",
            "tool_used": "Direct Answer",
            "error": str(e),
        }


def web_search_node(state: AgentState) -> dict:
    from app.tools.web_search_tool import web_search_tool
    try:
        context = web_search_tool(state["query"])
        return {"context": context, "tool_used": "Web Search"}
    except Exception as e:
        return {
            "context": "",
            "answer": f"Web search failed: {e}. Try rephrasing your query.",
            "tool_used": "Web Search",
            "error": str(e),
        }


def pdf_rag_node(state: AgentState) -> dict:
    from app.tools.pdf_rag_tool import pdf_rag_tool
    try:
        context = pdf_rag_tool(state["query"])
        return {"context": context, "tool_used": "PDF RAG"}
    except Exception as e:
        return {
            "context": "",
            "answer": f"PDF retrieval failed: {e}. Make sure PDFs have been ingested.",
            "tool_used": "PDF RAG",
            "error": str(e),
        }


def synthesize_node(state: AgentState) -> dict:
    # Skip synthesis if a node already set the answer (direct answer or error paths)
    if state.get("answer"):
        return {}

    context = state.get("context") or ""
    if not context:
        return {"answer": "No relevant information found for your query."}

    try:
        llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.7,
            num_ctx=4096,
        )
        prompt = SYNTHESIZE_PROMPT.format(context=context, query=state["query"])
        response = llm.invoke(prompt)
        return {"answer": response.content.strip()}
    except Exception as e:
        return {
            "answer": f"Synthesis failed: {e}\n\nRaw context:\n{context[:1000]}",
            "error": str(e),
        }


def route_decision(state: AgentState) -> str:
    return state.get("route", "direct")
