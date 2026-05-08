import os

from app.utils.config import TAVILY_API_KEY


def web_search_tool(query: str, max_results: int = 5) -> str:
    if not TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY is not set in .env")

    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

    from langchain_community.tools.tavily_search import TavilySearchResults

    search = TavilySearchResults(max_results=max_results)
    results = search.invoke(query)

    if not results:
        return "No web results found."

    formatted = []
    for i, r in enumerate(results, 1):
        url = r.get("url", "unknown source")
        content = r.get("content", "").strip()
        formatted.append(f"[Source {i}] {url}\n{content}")

    return "\n\n".join(formatted)
