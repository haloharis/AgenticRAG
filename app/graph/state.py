from typing import TypedDict, Optional, List


class AgentState(TypedDict):
    query: str
    route: Optional[str]
    context: Optional[str]
    answer: Optional[str]
    tool_used: Optional[str]
    error: Optional[str]
    chat_history: List[dict]
