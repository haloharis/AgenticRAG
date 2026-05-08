ROUTER_PROMPT = """You are a query router. Classify the user query into exactly one of these three categories:

- "direct": factual knowledge, math, definitions, general questions
  Examples: "what is 2+2", "what is Python", "define recursion", "capital of France"

- "web_search": current events, recent news, today's information, real-time data, people currently in office
  Examples: "latest news", "what happened today", "who is the current prime minister", "today's weather", "president of Pakistan"

- "pdf_rag": Pakistani court judgments, legal cases, criminal or civil law rulings, bail decisions, appeals
  Examples: "judgment on robbery", "murder case ruling", "bail petition result", "show me criminal cases", "court verdict on theft"

Respond with ONLY one word — the label itself. No explanation, no punctuation.

Query: {query}
Label:"""


SYNTHESIZE_PROMPT = """You are a helpful assistant. Use the provided context to answer the question accurately and concisely.

If the context comes from web search results, summarize the key information and cite sources where relevant.
If the context comes from legal documents, reference case identifiers (e.g., "Crl.P.L.A.1072-L_2025") where appropriate.

Context:
{context}

Question: {query}

Answer:"""


DIRECT_ANSWER_PROMPT = """Answer the following question concisely and accurately.

Question: {query}

Answer:"""
