"""
Streamlit frontend for the Financial Research Agent.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
import os

# Ensure project root is on the path so all internal imports work.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from agent.graph import build_graph
from config import GOOGLE_API_KEY


# ── Page configuration ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Financial Research Agent",
    page_icon="📊",
    layout="wide",
)

# ── Custom styling ────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .agent-details {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 12px;
        margin-top: 8px;
        font-size: 0.85em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")

    # API key status
    if GOOGLE_API_KEY:
        st.success("Gemini API key loaded", icon="✅")
    else:
        st.error("Missing GOOGLE_API_KEY — add it to your .env file", icon="🔑")

    st.divider()

    # Document ingestion
    st.subheader("Document Ingestion")
    st.caption("Load PDF files from the `data/` folder into the vector store.")

    if st.button("Run Ingestion", type="primary", use_container_width=True):
        with st.spinner("Ingesting documents..."):
            try:
                from rag.ingest import ingest

                count = ingest()
                if count > 0:
                    st.success(f"Ingested {count} chunks into ChromaDB.")
                else:
                    st.warning("No PDF files found in data/ folder.")
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    st.divider()

    # Collection info
    st.subheader("Vector Store Info")
    try:
        from rag.vector_store import get_chroma_client
        from config import CHROMA_COLLECTION_NAME

        client = get_chroma_client()
        try:
            coll = client.get_collection(CHROMA_COLLECTION_NAME)
            st.metric("Stored chunks", coll.count())
        except Exception:
            st.info("No collection yet — run ingestion first.")
    except Exception:
        st.info("ChromaDB not available.")

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_traces = []
        st.rerun()

    st.divider()
    st.caption("Built with LangGraph, Gemini, ChromaDB & Streamlit")


# ── Session state initialisation ──────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []          # list of {"role", "content"}
if "agent_traces" not in st.session_state:
    st.session_state.agent_traces = []      # parallel list of trace dicts
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()


# ── Main chat area ────────────────────────────────────────────────────────────

st.title("📊 Financial Research Agent")
st.caption(
    "Ask questions about company financials, earnings reports, and more. "
    "Upload PDFs to the `data/` folder and click **Run Ingestion** to get started."
)

# Render conversation history
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show agent trace for assistant messages
        if msg["role"] == "assistant" and i < len(st.session_state.agent_traces):
            trace = st.session_state.agent_traces[i]
            if trace:
                with st.expander("Agent details"):
                    if trace.get("route"):
                        st.markdown(f"**Route:** `{trace['route']}`")
                    if trace.get("context"):
                        st.markdown("**Retrieved context:**")
                        st.code(trace["context"][:2000], language="text")
                    if trace.get("tool_results"):
                        st.markdown("**Tool results:**")
                        for tr in trace["tool_results"]:
                            st.json(tr)

# Chat input
user_input = st.chat_input("Ask a financial question...")

if user_input:
    if not GOOGLE_API_KEY:
        st.error("Please set your GOOGLE_API_KEY in the .env file first.")
        st.stop()

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Placeholder for assistant trace
    st.session_state.agent_traces.append(None)  # placeholder for user msg

    # Run the agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Build LangGraph input — pass prior messages for conversation context
                from langchain_core.messages import HumanMessage, AIMessage

                prior_messages = []
                for msg in st.session_state.messages[:-1]:  # exclude current user msg
                    if msg["role"] == "user":
                        prior_messages.append(HumanMessage(content=msg["content"]))
                    else:
                        prior_messages.append(AIMessage(content=msg["content"]))

                agent_input = {
                    "query": user_input,
                    "context": "",
                    "response": "",
                    "tool_results": [],
                    "messages": prior_messages,
                    "route": "",
                }

                result = st.session_state.graph.invoke(agent_input)

                answer = result.get("response", "I'm sorry, I could not generate a response.")
                st.markdown(answer)

                # Build trace for expandable section
                trace = {
                    "route": result.get("route", ""),
                    "context": result.get("context", ""),
                    "tool_results": result.get("tool_results", []),
                }
                with st.expander("Agent details"):
                    if trace["route"]:
                        st.markdown(f"**Route:** `{trace['route']}`")
                    if trace["context"]:
                        st.markdown("**Retrieved context:**")
                        st.code(trace["context"][:2000], language="text")
                    if trace["tool_results"]:
                        st.markdown("**Tool results:**")
                        for tr in trace["tool_results"]:
                            st.json(tr)

            except Exception as exc:
                err = str(exc)
                if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
                    answer = (
                        "**Gemini API rate limit reached.** The free tier allows a limited "
                        "number of requests per minute and per day. Please wait ~30 seconds "
                        "and try again, or check your quota at "
                        "[ai.dev/rate-limit](https://ai.dev/rate-limit)."
                    )
                    st.warning(answer)
                else:
                    answer = f"An error occurred: {exc}"
                    st.error(answer)
                trace = {"error": str(exc)}

    # Store in session
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.agent_traces.append(trace)
