"""
Streamlit frontend for the Financial Research Agent.

Run with:
    python -m streamlit run app.py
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
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
    }

    /* Hero */
    .hero {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .hero h1 {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .hero p {
        color: #6b7280;
        font-size: 1.05rem;
        margin-top: 0;
    }

    /* Company pills */
    .company-pills {
        display: flex;
        justify-content: center;
        gap: 0.6rem;
        margin: 1rem 0 1.5rem 0;
        flex-wrap: wrap;
    }
    .pill {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8ecf8 100%);
        border: 1px solid #d1d9f0;
        border-radius: 999px;
        padding: 0.45rem 1.1rem;
        font-size: 0.88rem;
        font-weight: 500;
        color: #334155;
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #334155;
    }
    section[data-testid="stSidebar"] .stButton > button {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stMetric label {
        color: #94a3b8 !important;
    }
    section[data-testid="stSidebar"] .stMetric [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stAlert {
        background-color: rgba(255,255,255,0.08);
        border-color: rgba(255,255,255,0.15);
    }
    /* Compact sidebar spacing */
    section[data-testid="stSidebar"] .block-container,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1rem;
    }
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div {
        margin-bottom: -0.4rem;
    }
    section[data-testid="stSidebar"] hr {
        margin: 0.4rem 0;
    }
    section[data-testid="stSidebar"] .stMetric {
        padding: 0;
    }

    /* Suggestion cards */
    .suggestion-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.6rem;
        margin: 0.5rem 0 1.5rem 0;
    }
    .suggestion-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: #475569;
        transition: border-color 0.15s;
    }
    .suggestion-card:hover {
        border-color: #94a3b8;
    }
    .suggestion-card strong {
        color: #1e293b;
        display: block;
        margin-bottom: 0.15rem;
        font-size: 0.88rem;
    }

    /* Agent trace expander */
    .stExpander {
        border: 1px solid #e2e8f0 !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper: render agent trace ────────────────────────────────────────────────

def _escape_dollars(text: str) -> str:
    """Escape dollar signs so Streamlit doesn't render them as LaTeX."""
    return text.replace("$", "\\$")


_ROUTE_LABELS = {
    "retrieve": "📄 Document Retrieval",
    "tool": "🔧 Tool Execution",
    "direct": "💬 Direct Response",
}


def _render_trace(trace: dict) -> None:
    """Render agent trace details inside a Streamlit expander."""
    route = trace.get("route", "")
    if route:
        st.markdown(f"**Route:** {_ROUTE_LABELS.get(route, route)}")

    if trace.get("context"):
        st.markdown("**Retrieved context:**")
        st.code(trace["context"][:2000], language="text")

    if trace.get("tool_results"):
        st.markdown("**Tool results:**")
        for tr in trace["tool_results"]:
            st.json(tr)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("**📊 Financial Research Agent**")
    st.caption("🍎 Apple · 🟢 NVIDIA · 🥤 PepsiCo")

    if GOOGLE_API_KEY:
        st.success("API key loaded", icon="✅")
    else:
        st.error("Missing GOOGLE_API_KEY", icon="🔑")

    st.divider()

    # Ingestion + vector store in one section
    if st.button("Run Ingestion", type="primary", use_container_width=True):
        with st.spinner("Ingesting..."):
            try:
                from rag.ingest import ingest
                count = ingest()
                if count > 0:
                    st.success(f"{count} chunks stored.")
                else:
                    st.warning("No PDFs in data/ folder.")
            except Exception as exc:
                st.error(f"Failed: {exc}")

    try:
        from rag.vector_store import get_chroma_client
        from config import CHROMA_COLLECTION_NAME
        client = get_chroma_client()
        try:
            coll = client.get_collection(CHROMA_COLLECTION_NAME)
            st.metric("Stored chunks", coll.count())
        except Exception:
            st.caption("No collection yet — run ingestion.")
    except Exception:
        pass

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_traces = []
        st.rerun()

    st.caption("LangGraph · Gemini · ChromaDB · Streamlit")


# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_traces" not in st.session_state:
    st.session_state.agent_traces = []
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()


# ── Hero header ───────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
    <h1>📊 Financial Research Agent</h1>
    <p>AI-powered research assistant for company financial documents</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="company-pills">
    <span class="pill">🍎 Apple (AAPL)</span>
    <span class="pill">🟢 NVIDIA (NVDA)</span>
    <span class="pill">🥤 PepsiCo (PEP)</span>
</div>
""", unsafe_allow_html=True)


# ── Suggestion cards (only when conversation is empty) ────────────────────────

if not st.session_state.messages:
    st.markdown("""
<div class="suggestion-grid">
    <div class="suggestion-card">
        <strong>📄 Document Q&A</strong>
        "What was Apple's total revenue in fiscal year 2024?"
    </div>
    <div class="suggestion-card">
        <strong>📈 Comparisons</strong>
        "Compare the gross margins of Apple, NVIDIA, and PepsiCo."
    </div>
    <div class="suggestion-card">
        <strong>🔢 Calculations</strong>
        "If Apple's revenue grew from $383B to $391B, what is the growth rate?"
    </div>
    <div class="suggestion-card">
        <strong>🏢 Company Info</strong>
        "Tell me about NVDA — who is the CEO and what sector is it in?"
    </div>
</div>
    """, unsafe_allow_html=True)


# ── Chat history ──────────────────────────────────────────────────────────────

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(_escape_dollars(msg["content"]))

        if msg["role"] == "assistant" and i < len(st.session_state.agent_traces):
            trace = st.session_state.agent_traces[i]
            if trace and not trace.get("error"):
                with st.expander("🔍 Agent details"):
                    _render_trace(trace)


# ── Chat input ────────────────────────────────────────────────────────────────

user_input = st.chat_input("Ask about Apple, NVIDIA, or PepsiCo financials...")

if user_input:
    if not GOOGLE_API_KEY:
        st.error("Please set your GOOGLE_API_KEY in the .env file first.")
        st.stop()

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Placeholder for user-message trace
    st.session_state.agent_traces.append(None)

    # Run the agent
    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            try:
                from langchain_core.messages import HumanMessage, AIMessage

                prior_messages = []
                for msg in st.session_state.messages[:-1]:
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
                st.markdown(_escape_dollars(answer))

                trace = {
                    "route": result.get("route", ""),
                    "context": result.get("context", ""),
                    "tool_results": result.get("tool_results", []),
                }
                with st.expander("🔍 Agent details"):
                    _render_trace(trace)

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
