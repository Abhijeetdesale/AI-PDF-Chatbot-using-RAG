# Architecture — Offline AI PDF Chatbot (RAG)

## Overview

This document describes the complete technical architecture of the Offline AI PDF Chatbot built using Retrieval-Augmented Generation (RAG). The system is designed to operate entirely on a local machine without any internet dependency, cloud APIs, or external data transmission.

---

## Architectural Style

The system follows a **Pipeline Architecture** composed of two distinct phases:

- **Ingestion Pipeline** — Processes and indexes PDF documents into a local vector store.
- **Query Pipeline** — Handles user questions, retrieves relevant context, and generates answers via a local LLM.

Both pipelines are orchestrated through LangChain and exposed via a Streamlit frontend.

---

## High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         STREAMLIT FRONTEND                          │
│              (Upload PDFs  |  Ask Questions  |  View Answers)       │
└───────────────────┬─────────────────────────┬───────────────────────┘
                    │                         │
                    ▼                         ▼
       ┌────────────────────┐     ┌───────────────────────┐
       │  INGESTION PIPELINE│     │   QUERY PIPELINE      │
       │                    │     │                       │
       │  PDF Upload        │     │  User Question        │
       │       ↓            │     │       ↓               │
       │  Text Extraction   │     │  Embed Question       │
       │  (PyMuPDF)         │     │  (SentenceTransformer)│
       │       ↓            │     │       ↓               │
       │  Text Cleaning     │     │  Similarity Search    │
       │       ↓            │     │  (FAISS)              │
       │  Text Chunking     │     │       ↓               │
       │  (LangChain)       │     │  Top-K Chunks         │
       │       ↓            │     │  Retrieved            │
       │  Embed Chunks      │     │       ↓               │
       │  (SentenceTransf.) │     │  Prompt Construction  │
       │       ↓            │     │  (LangChain)          │
       │  Store in FAISS    │     │       ↓               │
       └────────────────────┘     │  Ollama (Phi-3 Mini)  │
                    │             │       ↓               │
                    │             │  Final AI Answer      │
                    ▼             └───────────────────────┘
          ┌──────────────┐
          │  FAISS Index │  ←──────── Shared Local Storage
          │  (vectorstore│
          │  /index)     │
          └──────────────┘
```

---

## Component Architecture

### 1. Frontend Layer — Streamlit (`app.py`)

Responsibilities:
- Render chat interface with conversation history
- Accept PDF uploads (single and multiple files)
- Send user queries to the RAG pipeline
- Display AI-generated answers with source citations
- Manage session state for conversation memory

### 2. PDF Processing Layer (`utils/pdf_reader.py`)

Responsibilities:
- Accept uploaded PDF file objects
- Extract raw text from all pages using PyMuPDF (`fitz`)
- Handle multi-page and multi-PDF extraction
- Return clean raw text strings per document

### 3. Text Chunking Layer (`utils/chunking.py`)

Responsibilities:
- Accept raw text from the PDF processing layer
- Split text using LangChain's `RecursiveCharacterTextSplitter`
- Apply chunking parameters: chunk size 800 characters, overlap 100 characters
- Return a list of `Document` objects with metadata (source filename, page number)

### 4. Embedding Layer (`utils/embeddings.py`)

Responsibilities:
- Load the `all-MiniLM-L6-v2` model via `sentence-transformers` (runs fully offline)
- Generate dense vector embeddings for each text chunk
- Wrap the model in a LangChain-compatible `HuggingFaceEmbeddings` object
- Provide the same embedding function for both ingestion and query phases

### 5. Vector Store Layer (`vectorstore/`)

Responsibilities:
- Accept embedded document chunks and persist them using FAISS
- Save the index to disk (`vectorstore/index.faiss` + `vectorstore/index.pkl`)
- Load an existing index on application startup
- Perform `similarity_search(query, k=4)` to return top-K relevant chunks

### 6. RAG Pipeline Layer (`utils/rag_pipeline.py`)

Responsibilities:
- Construct a LangChain `RetrievalQA` chain
- Connect the FAISS retriever to the local Ollama LLM
- Define the prompt template (context + question → answer)
- Manage conversation memory using `ConversationBufferMemory`
- Return the answer string along with source documents

### 7. LLM Layer — Ollama (`phi3:mini`)

Responsibilities:
- Serve the Phi-3 Mini model locally via Ollama's REST interface (`localhost:11434`)
- Accept prompts and return generated text completions
- Run entirely offline with no external API calls
- Interface with LangChain via `langchain_community.llms.Ollama`

---

## Data Flow

### Ingestion Flow

```
PDF File(s)
    → PyMuPDF extracts raw text
    → LangChain RecursiveCharacterTextSplitter creates chunks
    → SentenceTransformer (all-MiniLM-L6-v2) generates embeddings
    → FAISS index stores vectors + metadata to disk
```

### Query Flow

```
User Question (string)
    → SentenceTransformer embeds the question
    → FAISS performs cosine similarity search → Top 4 chunks
    → LangChain constructs prompt: [System Prompt + Context Chunks + Question]
    → Ollama (Phi-3 Mini) generates answer
    → Answer + Source Citations returned to Streamlit UI
```

---

## Directory Structure

```
offline-rag-chatbot/
│
├── app.py                    # Streamlit entry point
├── requirements.txt          # Python dependencies
│
├── data/                     # Temporary raw text storage
├── pdfs/                     # Uploaded PDF files
├── vectorstore/              # FAISS index files
│   ├── index.faiss
│   └── index.pkl
│
├── utils/
│   ├── pdf_reader.py         # PDF text extraction
│   ├── chunking.py           # Text splitting logic
│   ├── embeddings.py         # Embedding model loader
│   └── rag_pipeline.py       # LangChain RAG chain builder
│
└── models/                   # (Managed by Ollama externally)
```

---

## Technology Stack Summary

| Layer           | Technology                    | Version / Notes         |
|-----------------|-------------------------------|-------------------------|
| Frontend        | Streamlit                     | ≥ 1.32                  |
| PDF Parsing     | PyMuPDF (fitz)                | ≥ 1.23                  |
| RAG Framework   | LangChain                     | ≥ 0.1.x                 |
| Embeddings      | sentence-transformers         | all-MiniLM-L6-v2        |
| Vector DB       | FAISS                         | faiss-cpu                |
| Local LLM       | Ollama                        | ≥ 0.1.x                 |
| LLM Model       | Phi-3 Mini                    | phi3:mini via Ollama    |
| Language        | Python                        | 3.10+                   |

---

## Offline Guarantee

Every component in the architecture operates without internet access:

- PyMuPDF — local file processing
- SentenceTransformers — model weights cached locally after first download
- FAISS — in-process library, no network calls
- Ollama + Phi-3 Mini — model pulled once, served locally forever
- LangChain — orchestration only, no cloud calls in this configuration
- Streamlit — runs on `localhost:8501`

---

## Scalability Considerations

- FAISS `IndexFlatL2` is suitable for up to ~50,000 chunks; upgrade to `IndexIVFFlat` for larger corpora.
- Multiple PDFs are supported; each adds chunks to the same index.
- Conversation memory is session-scoped; for persistent memory, integrate SQLite via `ConversationSummaryBufferMemory`.
