# 📊 Financial Research Agent

A RAG-powered financial research agent that ingests company financial documents (earnings reports, 10-K summaries, annual reports), stores them in a vector database, and answers natural language questions using retrieval-augmented generation and tool use. Built with Google Gemini, LangGraph, LangChain, ChromaDB, and Streamlit for a Gen AI university course project.

## Architecture

```mermaid
graph TD
    U[User Query] --> APP[Streamlit UI]
    APP --> R[Router Node]
    R -->|"retrieve"| RET[Retriever Node]
    R -->|"tool"| TE[Tool Executor Node]
    R -->|"direct"| RESP[Responder Node]

    RET --> VDB[(ChromaDB Vector Store)]
    VDB --> RET
    RET --> RESP

    TE --> CALC[Calculator Tool]
    TE --> CI[Company Info Tool]
    TE --> RESP

    RESP --> LLM[Gemini LLM]
    LLM --> RESP
    RESP --> APP
    APP --> U

    subgraph RAG Pipeline
        PDF[PDF Documents] --> LOAD[PyPDF Loader]
        LOAD --> CHUNK[Text Splitter]
        CHUNK --> EMB[Gemini Embeddings]
        EMB --> VDB
    end

    subgraph LangGraph Agent
        R
        RET
        TE
        RESP
    end
```

## Project Structure

```
financial-research-agent/
├── app.py                  # Streamlit frontend
├── agent/
│   ├── __init__.py
│   ├── graph.py            # LangGraph agent definition
│   ├── nodes.py            # Agent nodes (router, retriever, tool executor, responder)
│   ├── tools.py            # Tool definitions (calculator, company info)
│   └── state.py            # Agent state schema
├── rag/
│   ├── __init__.py
│   ├── ingest.py           # Document loading, chunking, embedding
│   ├── retriever.py        # Vector store query logic
│   └── vector_store.py     # ChromaDB setup
├── data/                   # Place your PDF documents here
├── config.py               # API keys, model names, constants
├── requirements.txt
├── .env.example
└── README.md
```

## Setup Instructions

### 1. Clone and install dependencies

```bash
cd financial-research-agent
pip install -r requirements.txt
```

### 2. Configure your API key

```bash
cp .env.example .env
```

Edit `.env` and add your Google Gemini API key:

```
GOOGLE_API_KEY=your-actual-api-key
```

Get a free API key at [Google AI Studio](https://aistudio.google.com/apikey).

### 3. Add financial documents

Place one or more PDF files (earnings reports, 10-K summaries, etc.) in the `data/` folder. See [`data/README.md`](data/README.md) for the specific documents used in this project and links to download them from SEC EDGAR.

### 4. Ingest documents

```bash
python -m rag.ingest
```

This loads all PDFs, chunks them, generates embeddings via Gemini, and stores them in a local ChromaDB database. The ingestion pipeline is **resumable** — if it gets interrupted by a rate limit, just re-run the same command and it will pick up where it left off.

### 5. Run the application

```bash
python -m streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

> **Note:** You can also run `streamlit run app.py` directly if `streamlit` is on your PATH.

## Example Questions

Once you have ingested some financial documents, try questions like:

- "What was Apple's total revenue in the last fiscal year?"
- "Summarize the key risks mentioned in the 10-K filing."
- "What is the year-over-year revenue growth rate?"
- "Tell me about NVDA" *(uses the company info tool)*
- "Calculate the percentage change from 150 to 185" *(uses the calculator tool)*
- "What are the main business segments described in the annual report?"
- "Compare the gross margins mentioned across the documents."

## How It Works

1. **Document Ingestion** — PDFs are loaded with LangChain's `PyPDFLoader`, split into overlapping chunks (1000 chars, 200 overlap), embedded with Gemini's embedding model, and stored in ChromaDB. The pipeline is resumable and includes rate-limit back-off for the free tier.

2. **Query Routing** — When a user asks a question, the LangGraph agent's router node uses Gemini to classify the query as needing document retrieval, a tool call, or a direct response.

3. **Retrieval** — For document questions, the retriever searches ChromaDB for the top-5 most relevant chunks using cosine similarity.

4. **Tool Execution** — For calculation or company info requests, the appropriate tool is called.

5. **Response Generation** — The responder node feeds the retrieved context and/or tool results to Gemini to produce a grounded, cited answer. All LLM calls include automatic retry with back-off on rate-limit errors.

## Possible Extensions

- **Multi-agent architecture** — Add specialized agents for different tasks (e.g., one for SEC filings, one for news, one for quantitative analysis).
- **Live data integration** — Connect to financial APIs (Yahoo Finance, Alpha Vantage) for real-time stock data and news.
- **Memory persistence** — Store conversation history in a database so users can continue past sessions.
- **Advanced chunking** — Use semantic chunking or document-aware splitting that respects table and heading boundaries.
- **Evaluation framework** — Add RAGAS or similar evaluation metrics to measure retrieval quality and answer faithfulness.
- **Authentication & multi-tenancy** — Add user accounts so different users can maintain separate document collections.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Google Gemini 2.5 Flash (via `langchain-google-genai`) |
| Agent Framework | LangGraph |
| RAG Pipeline | LangChain |
| Vector Store | ChromaDB (local, persistent) |
| Embeddings | Gemini `models/gemini-embedding-001` |
| Frontend | Streamlit |
| Language | Python 3.10+ |
