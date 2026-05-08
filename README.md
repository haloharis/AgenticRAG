# AgenticRAG — Pakistani Court Judgment Search

An Agentic RAG system that dynamically routes user queries to the right tool at runtime using LangGraph and a local LLM.

## Architecture

```
User Query
    │
    ▼
[Router Node]  ←  qwen2.5:1.5b (Ollama)
    │
    ├── "direct"      →  LLM answers directly
    ├── "web_search"  →  Tavily API  →  [Synthesize]  →  Answer
    └── "pdf_rag"     →  ChromaDB    →  [Synthesize]  →  Answer
```

The router uses a fast keyword pre-filter first, then falls back to the LLM for ambiguous queries.

## Tech Stack

| Component | Technology |
|---|---|
| Orchestration | LangGraph |
| Local LLM | Ollama · `qwen2.5:1.5b` |
| Embeddings | Ollama · `nomic-embed-text` |
| Vector Store | ChromaDB |
| Web Search | Tavily API |
| Frontend | Streamlit |

## Project Structure

```
AgenticRAG/
├── app/
│   ├── graph/
│   │   ├── state.py           # AgentState TypedDict
│   │   ├── nodes.py           # Router, tool, and synthesize nodes
│   │   └── graph_builder.py   # Compiles the LangGraph
│   ├── tools/
│   │   ├── direct_answer_tool.py
│   │   ├── web_search_tool.py
│   │   └── pdf_rag_tool.py
│   ├── vectorstore/
│   │   ├── ingest.py          # PDF ingestion pipeline
│   │   └── retriever.py       # Cached ChromaDB retriever
│   └── utils/
│       ├── config.py          # Environment constants
│       └── prompts.py         # All LLM prompt templates
├── Data/
│   └── judgementpdfs/         # 61 Pakistani court judgment PDFs
├── frontend/
│   └── streamlit_app.py
├── main.py
├── requirements.txt
└── .env.example
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Pull Ollama models

```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and add your Tavily API key (get one free at [tavily.com](https://tavily.com)):

```
TAVILY_API_KEY=your_key_here
```

### 4. Ingest PDFs (first time only)

```bash
python main.py --ingest
```

This loads all 61 PDFs, chunks them, and embeds them into ChromaDB. Takes 5–20 minutes depending on hardware. Re-running is safe — it skips if already ingested.

```bash
python main.py --ingest --force   # re-ingest from scratch
```

### 5. Run the app

```bash
python main.py
```

Opens Streamlit at `http://localhost:8501`. You can also trigger ingestion from the sidebar.

## Example Queries

| Query | Route | Reason |
|---|---|---|
| `2 + 2` | Direct | Math fact |
| `what is machine learning` | Direct | General knowledge |
| `latest news in Pakistan` | Web Search | Current events |
| `who is the prime minister` | Web Search | Real-time info |
| `judgment on robbery` | PDF RAG | Legal keyword |
| `bail petition result` | PDF RAG | Legal keyword |
| `Crl.P.L.A. case 2025` | PDF RAG | Court case reference |

## Streamlit UI

- **Chat interface** with persistent message history
- **Tool badge** on each response (green = Direct, orange = Web, blue = PDF RAG)
- **Sidebar** shows ChromaDB index status and ingestion controls

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `TAVILY_API_KEY` | — | Required for web search |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Chat model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Vector store path |
| `PDF_DIR` | `./Data/judgementpdfs` | PDF source directory |
