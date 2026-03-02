"""
Agent state schema for the LangGraph financial research agent.

The state is a TypedDict that flows through every node in the graph.
LangGraph automatically merges updates returned by each node.
"""

from __future__ import annotations

from typing import Annotated, Any, List, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """Shared state that travels through the LangGraph agent.

    Attributes:
        query: The latest user question.
        context: Retrieved RAG chunks (formatted string).
        response: The final answer produced by the responder node.
        tool_results: Outputs from any tools that were called.
        messages: Full conversation history (managed by ``add_messages`` reducer).
        route: The routing decision made by the router node.
    """

    query: str
    context: str
    response: str
    tool_results: List[dict[str, Any]]
    messages: Annotated[Sequence[BaseMessage], add_messages]
    route: str
