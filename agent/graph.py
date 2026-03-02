"""
LangGraph agent definition.

Builds a ``StateGraph`` with four nodes (router → retriever / tool_executor →
responder) connected by conditional edges.

Usage::

    from agent.graph import build_graph
    graph = build_graph()
    result = graph.invoke({"query": "What was Apple's revenue last quarter?"})
    print(result["response"])
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from agent.nodes import (
    responder_node,
    retriever_node,
    router_node,
    tool_executor_node,
)
from agent.state import AgentState


def _route_decision(state: AgentState) -> str:
    """
    Conditional edge function.

    Reads ``state["route"]`` (set by the router node) and returns the name of
    the next node:
      - ``"retrieve"``  → ``retriever``
      - ``"tool"``      → ``tool_executor``
      - ``"direct"``    → ``responder`` (skip retrieval / tools entirely)
    """
    route = state.get("route", "retrieve")
    if route == "tool":
        return "tool_executor"
    elif route == "direct":
        return "responder"
    else:
        return "retriever"


def build_graph() -> StateGraph:
    """
    Construct and compile the LangGraph agent.

    Graph topology::

        START → router ─┬─ "retrieve" ─→ retriever ──→ responder → END
                         ├─ "tool"     ─→ tool_executor → responder → END
                         └─ "direct"   ─→ responder ──→ END

    Returns:
        A compiled LangGraph ``StateGraph`` ready to be invoked.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("router", router_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("responder", responder_node)

    # Entry point
    graph.set_entry_point("router")

    # Conditional edges from router
    graph.add_conditional_edges(
        "router",
        _route_decision,
        {
            "retriever": "retriever",
            "tool_executor": "tool_executor",
            "responder": "responder",
        },
    )

    # After retrieval or tool execution, always go to responder
    graph.add_edge("retriever", "responder")
    graph.add_edge("tool_executor", "responder")

    # Responder is the terminal node
    graph.add_edge("responder", END)

    return graph.compile()
