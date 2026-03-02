"""
LangGraph node functions for the financial research agent.

Each function takes the current ``AgentState`` and returns a dict with the
fields it wants to update.  LangGraph merges these updates automatically.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.state import AgentState
from agent.tools import TOOL_REGISTRY
from config import GEMINI_MODEL, GOOGLE_API_KEY
from rag.retriever import retrieve_context_string

# Maximum retries and base wait (seconds) for Gemini rate-limit back-off.
_MAX_RETRIES = 3
_BASE_WAIT = 30


def _get_llm() -> ChatGoogleGenerativeAI:
    """Return a ChatGoogleGenerativeAI instance."""
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3,
        convert_system_message_to_human=True,
    )


def _invoke_with_retry(llm: ChatGoogleGenerativeAI, messages: list) -> Any:
    """Invoke the LLM with automatic retry on 429 / RESOURCE_EXHAUSTED errors.

    Uses exponential back-off: 30 s → 60 s → 90 s.
    If the daily quota is exhausted, raises immediately so the caller can
    show a clear message to the user.
    """
    for attempt in range(_MAX_RETRIES):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            err = str(exc)
            is_rate_limit = "429" in err or "RESOURCE_EXHAUSTED" in err
            if not is_rate_limit:
                raise  # not a rate-limit error — don't retry

            # If it's a *daily* quota, retrying won't help
            if "PerDay" in err or "per_day" in err:
                raise RuntimeError(
                    "Gemini daily quota exhausted. Please wait until your quota resets "
                    "(usually midnight Pacific Time) or upgrade to a paid plan."
                ) from exc

            wait = _BASE_WAIT * (attempt + 1)
            print(f"[agent] Rate limited — retrying in {wait}s (attempt {attempt + 1}/{_MAX_RETRIES}) ...")
            time.sleep(wait)

    # All retries exhausted
    raise RuntimeError(
        "Gemini API rate limit reached after multiple retries. "
        "Please wait a minute and try again."
    )


# ── Router node ───────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> dict[str, Any]:
    """
    Analyse the user query and decide the next step.

    Possible routes:
      - ``"retrieve"``  — the question is about financial documents / earnings.
      - ``"tool"``      — the question asks for a calculation or company lookup.
      - ``"direct"``    — a greeting or general question that needs no extra data.

    The router uses Gemini to classify the query so it can handle nuance.
    """
    llm = _get_llm()

    tool_descriptions = "\n".join(
        f"- {name}: {info['description']}" for name, info in TOOL_REGISTRY.items()
    )

    prompt = f"""You are a routing assistant for a financial research agent.
Given the user query below, decide the best action.

Available tools:
{tool_descriptions}

Respond with EXACTLY one JSON object (no extra text) with these fields:
- "route": one of "retrieve", "tool", or "direct"
- "tool_name": (only if route is "tool") the tool to call — one of {list(TOOL_REGISTRY.keys())}
- "tool_input": (only if route is "tool") the input string for the tool
- "reasoning": a one-sentence explanation

Routing rules:
1. If the query is about earnings, revenue, financial statements, annual reports,
   or anything that would be in a company's financial filings → "retrieve".
2. If the query asks for a calculation (percentage, ratio, growth) → "tool" with tool_name="calculator".
3. If the query asks for basic company info (CEO, sector, market cap) → "tool" with tool_name="company_info".
4. For greetings, thank-yous, or general chat → "direct".
5. When in doubt, prefer "retrieve" — it is better to search the documents than to guess.

User query: {state["query"]}
"""
    response = _invoke_with_retry(llm, [HumanMessage(content=prompt)])
    text = response.content.strip()

    # Parse the JSON from the response (handle markdown code fences)
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*$", "", text)

    try:
        decision = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: if we can't parse, retrieve documents (safe default)
        decision = {"route": "retrieve", "reasoning": "Could not parse router output; defaulting to retrieval."}

    route = decision.get("route", "retrieve")
    return {
        "route": route,
        "tool_results": state.get("tool_results", []),
        # Stash tool_name/tool_input in tool_results temporarily so tool_executor can read them
        **( {"tool_results": [{"tool_name": decision.get("tool_name", ""),
                               "tool_input": decision.get("tool_input", ""),
                               "reasoning": decision.get("reasoning", "")}]}
            if route == "tool" else {}
        ),
    }


# ── Retriever node ────────────────────────────────────────────────────────────

def retriever_node(state: AgentState) -> dict[str, Any]:
    """Query the RAG vector store and return relevant context."""
    query = state["query"]
    context = retrieve_context_string(query)
    return {"context": context}


# ── Tool executor node ────────────────────────────────────────────────────────

def tool_executor_node(state: AgentState) -> dict[str, Any]:
    """Run the tool chosen by the router and store the result."""
    tool_info = state.get("tool_results", [{}])
    if not tool_info:
        return {"tool_results": [{"error": "No tool information provided by router."}]}

    info = tool_info[0] if isinstance(tool_info, list) else tool_info
    tool_name = info.get("tool_name", "")
    tool_input = info.get("tool_input", "")

    tool_entry = TOOL_REGISTRY.get(tool_name)
    if tool_entry is None:
        return {"tool_results": [{"error": f"Unknown tool '{tool_name}'."}]}

    result = tool_entry["fn"](tool_input)
    return {
        "tool_results": [
            {
                "tool_name": tool_name,
                "tool_input": tool_input,
                "result": result,
            }
        ]
    }


# ── Responder node ────────────────────────────────────────────────────────────

def responder_node(state: AgentState) -> dict[str, Any]:
    """
    Generate the final answer using Gemini, incorporating any retrieved context
    and/or tool results.
    """
    llm = _get_llm()

    # Build a system-style preamble
    system = (
        "You are a helpful financial research assistant. "
        "Answer the user's question using the provided context and tool results. "
        "If the context does not contain enough information, say so honestly. "
        "Cite sources (filename and page number) when referencing document content. "
        "Be concise and professional."
    )

    # Assemble supporting information
    supporting: list[str] = []

    context = state.get("context", "")
    if context and context != "No relevant documents found in the knowledge base.":
        supporting.append(f"### Retrieved document context\n{context}")

    tool_results = state.get("tool_results", [])
    for tr in tool_results:
        if "result" in tr:
            supporting.append(
                f"### Tool result ({tr.get('tool_name', 'unknown')})\n"
                f"Input: {tr.get('tool_input', '')}\n"
                f"Output: {tr['result']}"
            )

    user_block = f"Question: {state['query']}"
    if supporting:
        user_block += "\n\n" + "\n\n".join(supporting)

    messages = [
        HumanMessage(content=system),
        *list(state.get("messages", [])),
        HumanMessage(content=user_block),
    ]

    response = _invoke_with_retry(llm, messages)
    answer = response.content

    return {
        "response": answer,
        "messages": [
            HumanMessage(content=state["query"]),
            AIMessage(content=answer),
        ],
    }
