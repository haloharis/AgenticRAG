from langgraph.graph import StateGraph, END

from app.graph.state import AgentState
from app.graph.nodes import (
    router_node,
    direct_answer_node,
    web_search_node,
    pdf_rag_node,
    synthesize_node,
    route_decision,
)


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("direct_answer", direct_answer_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("pdf_rag", pdf_rag_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "direct": "direct_answer",
            "web_search": "web_search",
            "pdf_rag": "pdf_rag",
        },
    )

    graph.add_edge("direct_answer", "synthesize")
    graph.add_edge("web_search", "synthesize")
    graph.add_edge("pdf_rag", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
