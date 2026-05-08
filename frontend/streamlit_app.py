import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from app.graph.graph_builder import build_graph
from app.graph.state import AgentState
from app.vectorstore.retriever import get_collection_count


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgenticRAG — Pakistani Court Judgments",
    page_icon="⚖️",
    layout="wide",
)

# ── Cached resources (survive reruns and multi-user sessions) ─────────────────
@st.cache_resource(show_spinner=False)
def get_compiled_graph():
    return build_graph()


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚖️ AgenticRAG")
    st.caption("Pakistani Court Judgments · LangGraph + Ollama")

    st.divider()

    st.subheader("Vector Store Status")
    doc_count = get_collection_count()
    if doc_count > 0:
        st.success(f"✅ {doc_count} chunks indexed")
    else:
        st.warning("⚠️ No documents indexed yet")

    if st.button("📄 Ingest PDFs", use_container_width=True):
        with st.spinner("Ingesting PDFs… this may take several minutes on first run."):
            from app.vectorstore.ingest import ingest_pipeline
            result = ingest_pipeline(force=False)

        if result["status"] == "success":
            st.success(
                f"Done! {result['documents']} pages → {result['chunks']} chunks"
            )
            st.cache_resource.clear()
            st.rerun()
        elif result["status"] == "skipped":
            st.info("Already ingested. Use force re-ingest to rebuild.")
        else:
            st.error(f"Ingestion failed: {result.get('reason')}")

    if st.button("🔄 Force Re-ingest", use_container_width=True):
        with st.spinner("Re-ingesting all PDFs…"):
            from app.vectorstore.ingest import ingest_pipeline
            result = ingest_pipeline(force=True)
        if result["status"] == "success":
            st.success(
                f"Re-indexed! {result['documents']} pages → {result['chunks']} chunks"
            )
            st.cache_resource.clear()
            st.rerun()
        else:
            st.error(f"Failed: {result.get('reason')}")

    st.divider()

    st.subheader("How it works")
    st.markdown(
        """
**Router** classifies every query:

🟢 **Direct** — math, facts, definitions
🟠 **Web Search** — news, current events
🔵 **PDF RAG** — court judgments, legal cases
        """
    )

    st.divider()

    from app.utils.config import OLLAMA_MODEL
    st.caption(f"Model: `{OLLAMA_MODEL}`")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Badge helper ──────────────────────────────────────────────────────────────
_BADGE_STYLES = {
    "Direct Answer": ("🟢", "#2e7d32", "Direct Answer"),
    "Web Search":    ("🟠", "#e65100", "Web Search"),
    "PDF RAG":       ("🔵", "#1565c0", "PDF RAG"),
}

def render_badge(tool_used: str):
    icon, color, label = _BADGE_STYLES.get(
        tool_used, ("⚪", "#555", tool_used or "Unknown")
    )
    st.markdown(
        f'<span style="background:{color};color:white;padding:3px 10px;'
        f'border-radius:12px;font-size:0.75em;font-weight:600">'
        f'{icon} {label}</span>',
        unsafe_allow_html=True,
    )


# ── Main chat UI ──────────────────────────────────────────────────────────────
st.title("AgenticRAG — Pakistani Court Judgments")
st.caption(
    "Ask anything. The agent routes your query to the right tool automatically."
)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("tool_used"):
            render_badge(msg["tool_used"])

# Handle new input
if prompt := st.chat_input("Ask about court cases, current events, or anything…"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            graph = get_compiled_graph()
            initial_state: AgentState = {
                "query": prompt,
                "route": None,
                "context": None,
                "answer": None,
                "tool_used": None,
                "error": None,
                "chat_history": [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ],
            }
            result = graph.invoke(initial_state)

        answer = result.get("answer") or "I could not generate a response."
        tool_used = result.get("tool_used", "")
        error = result.get("error")

        if error:
            st.warning(f"⚠️ Note: {error}")

        st.markdown(answer)
        if tool_used:
            render_badge(tool_used)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "tool_used": tool_used}
    )
