from langchain_ollama import ChatOllama

from app.utils.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.utils.prompts import DIRECT_ANSWER_PROMPT


def direct_answer_tool(query: str) -> str:
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.7,
        num_ctx=2048,
    )
    prompt = DIRECT_ANSWER_PROMPT.format(query=query)
    response = llm.invoke(prompt)
    return response.content.strip()
