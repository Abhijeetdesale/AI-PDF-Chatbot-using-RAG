# System Design — Offline AI PDF Chatbot (RAG)

**Project:** Offline AI PDF Chatbot using Retrieval-Augmented Generation  
**Version:** 1.0  
**Stack:** Python · LangChain · PyMuPDF · SentenceTransformers · FAISS · Ollama · Streamlit

---

## 1. System Overview

The system is a single-machine, locally-hosted AI application. It has no microservices, no remote databases, and no cloud components. All processing — from PDF parsing to LLM inference — happens within a single Python process (plus the Ollama sidecar process).

The system operates in two modes:

- **Ingestion Mode:** User uploads PDFs → system processes, embeds, and indexes them.
- **Query Mode:** User asks questions → system retrieves relevant chunks and generates answers.

---

## 2. System Context Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                          LOCAL MACHINE                               │
│                                                                      │
│   ┌──────────────────┐         ┌──────────────────────────────────┐ │
│   │   USER BROWSER   │◄───────►│   STREAMLIT APP  (port 8501)     │ │
│   │  (localhost:8501)│         │   app.py                         │ │
│   └──────────────────┘         └──────────┬───────────────────────┘ │
│                                           │                         │
│                          ┌────────────────┼─────────────────┐       │
│                          ▼                ▼                 ▼       │
│                  ┌──────────────┐  ┌──────────────┐  ┌──────────┐  │
│                  │ PDF Reader   │  │ Chunker +     │  │ FAISS    │  │
│                  │ (PyMuPDF)    │  │ Embedder      │  │ Index    │  │
│                  └──────────────┘  │ (LangChain +  │  │ (disk)   │  │
│                                    │  SentTrans.)  │  └────┬─────┘  │
│                                    └───────────────┘       │        │
│                                                             │        │
│                          ┌──────────────────────────────────┘        │
│                          ▼                                           │
│                  ┌──────────────────────┐                            │
│                  │  OLLAMA SERVER       │                            │
│                  │  (localhost:11434)   │                            │
│                  │  Model: phi3:mini    │                            │
│                  └──────────────────────┘                            │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘

         ◄── All communication is loopback (127.0.0.1) ──►
         ◄── No external network traffic during operation ──►
```

---

## 3. Component Design

### 3.1 Streamlit Frontend (`app.py`)

**Type:** Monolithic single-page app  
**Port:** 8501  
**State Management:** `st.session_state` (in-memory, session-scoped)

State variables:

| Key             | Type               | Description                           |
|-----------------|--------------------|---------------------------------------|
| `chat_history`  | `list[dict]`       | Stores all user/assistant messages    |
| `rag_chain`     | `RetrievalQA`      | Loaded RAG chain object               |

Lifecycle:
1. On load: initialise session state, check for existing FAISS index.
2. On PDF upload + process: run full ingestion pipeline, build RAG chain.
3. On chat input: run query pipeline, append result to history.

---

### 3.2 PDF Reader (`utils/pdf_reader.py`)

**Library:** PyMuPDF (`fitz`)  
**Input:** File path (string) or list of file paths  
**Output:** `dict[str, str]` — `{filename: extracted_text}`

Design decisions:
- Page-by-page extraction to handle large files without memory spikes.
- No OCR in MVP; scanned PDFs return empty or minimal text.
- Text is returned as-is; whitespace normalisation is delegated to the chunker.

---

### 3.3 Text Chunker (`utils/chunking.py`)

**Library:** LangChain `RecursiveCharacterTextSplitter`  
**Input:** Raw text string + source filename  
**Output:** `list[Document]` with `page_content` and `metadata`

Chunking strategy — `RecursiveCharacterTextSplitter` splits in this priority order:

```
"\n\n"  →  Paragraph boundaries (preferred split point)
"\n"    →  Line boundaries
"."     →  Sentence boundaries
" "     →  Word boundaries (last resort)
""      →  Character split (never ideal)
```

This preserves semantic coherence better than a fixed-size character splitter.

**Chunk parameters:**

```
chunk_size    = 800  characters
chunk_overlap = 100  characters
```

Metadata attached to each chunk:
```python
{"source": "filename.pdf"}
```

---

### 3.4 Embedding Model (`utils/embeddings.py`)

**Model:** `sentence-transformers/all-MiniLM-L6-v2`  
**Library:** `sentence-transformers` + `langchain-community HuggingFaceEmbeddings`  
**Vector dimensions:** 384  
**Device:** CPU (GPU auto-detected if available)

The same model instance is used for both:
- Encoding document chunks at ingestion time.
- Encoding user queries at retrieval time.

This is critical — the query and document vectors must be in the same embedding space.

Model caching:
- First run downloads weights to `~/.cache/huggingface/`.
- All subsequent runs load from cache — fully offline.

---

### 3.5 Vector Store (`vectorstore/`)

**Library:** FAISS (`faiss-cpu`)  
**Index type:** `IndexFlatL2` (exact nearest neighbour, L2 distance)  
**Persistence:** Local disk via LangChain's `FAISS.save_local()` / `FAISS.load_local()`

Persisted files:
```
vectorstore/
├── index.faiss     # The binary FAISS index
└── index.pkl       # Python pickle of document metadata + texts
```

Similarity search at query time:
```python
vectorstore.similarity_search(query_embedding, k=4)
```

Returns the 4 most semantically similar chunks to the query.

**Why FAISS over ChromaDB?**

| Factor       | FAISS                        | ChromaDB                     |
|--------------|------------------------------|------------------------------|
| Dependencies | Single C++ library           | Heavier Python stack         |
| Speed        | Very fast (C++ core)         | Slightly slower              |
| Persistence  | File-based (simple)          | Embedded DB                  |
| MVP fit      | Excellent                    | Good                         |

FAISS is chosen for its simplicity, speed, and minimal dependencies.

---

### 3.6 RAG Pipeline (`utils/rag_pipeline.py`)

**Framework:** LangChain `RetrievalQA`  
**Chain type:** `stuff` (all chunks stuffed into a single prompt)

Prompt design:

```
[SYSTEM INSTRUCTION]
You are a helpful assistant that answers questions based strictly on the 
provided context from uploaded documents. If the answer is not in the 
context, say so. Do not make up answers.

[CONTEXT]
<Chunk 1 text>
<Chunk 2 text>
<Chunk 3 text>
<Chunk 4 text>

[QUESTION]
<User's question>

[ANSWER]
```

LangChain chain configuration:

```python
RetrievalQA.from_chain_type(
    llm=Ollama(model="phi3:mini", temperature=0.1),
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": custom_prompt}
)
```

Return value:
```python
{
    "result": "The answer text...",
    "source_documents": [Document(...), ...]
}
```

---

### 3.7 Local LLM — Ollama + Phi-3 Mini

**Runner:** Ollama  
**Model:** `phi3:mini` (Microsoft Phi-3 Mini 4K Instruct, ~2.2B parameters)  
**Interface:** REST API on `localhost:11434`  
**LangChain wrapper:** `langchain_community.llms.Ollama`

Ollama acts as a sidecar process. The Streamlit app communicates with it over loopback HTTP — no internet required.

Why Phi-3 Mini for MVP:

| Property       | Value                                       |
|----------------|---------------------------------------------|
| Parameters     | ~2.2B (Q4 quantized)                        |
| RAM needed     | ~4–6 GB                                     |
| Context window | 4096 tokens                                 |
| Strengths      | Instruction following, factual Q&A, RAG     |
| Speed          | Fast on CPU; excellent on GPU               |

---

## 4. Data Design

### 4.1 Data at Rest

| Location              | Content                             | Format       |
|-----------------------|-------------------------------------|--------------|
| `pdfs/`               | Original uploaded PDF files         | Binary PDF   |
| `vectorstore/index.faiss` | FAISS vector index             | Binary       |
| `vectorstore/index.pkl`   | Document texts and metadata     | Pickle       |
| `~/.cache/huggingface/`  | Embedding model weights          | PyTorch      |
| `~/.ollama/models/`      | Phi-3 Mini model weights         | GGUF/Binary  |

### 4.2 Data in Memory (Session)

| Object              | Size estimate               | Lifetime              |
|---------------------|-----------------------------|-----------------------|
| Extracted text      | ~1MB per 100-page PDF       | Ingestion only        |
| Chunk list          | ~500KB per 100-page PDF     | Ingestion only        |
| FAISS index         | ~384 bytes × N chunks       | Full session          |
| Embedding model     | ~90MB                       | Full session          |
| Chat history        | Negligible                  | Session               |
| RAG chain object    | Lightweight wrapper         | Session               |

### 4.3 No PII Transmission

No user data, document content, queries, or answers are ever sent outside `localhost`. The system has no telemetry, analytics, or logging to external endpoints.

---

## 5. Sequence Diagrams

### Ingestion Sequence

```
User          Streamlit      pdf_reader    chunking      embeddings     FAISS
 │                │               │             │              │           │
 │──Upload PDFs──►│               │             │              │           │
 │                │──extract()───►│             │              │           │
 │                │◄──raw texts───│             │              │           │
 │                │──chunk()─────────────────►  │              │           │
 │                │◄──Document list──────────── │              │           │
 │                │──embed()──────────────────────────────────►│           │
 │                │◄──embeddings──────────────────────────────-│           │
 │                │──from_documents()──────────────────────────────────────►│
 │                │──save_local()──────────────────────────────────────────►│
 │                │◄──"Indexing complete"──────────────────────────────────-│
 │◄──"X chunks indexed"─│
```

### Query Sequence

```
User          Streamlit      FAISS         Ollama
 │                │              │             │
 │──Question─────►│              │             │
 │                │──embed query─►             │
 │                │──search(k=4)─►             │
 │                │◄──top 4 chunks             │
 │                │──build prompt──────────────►│
 │                │◄──generated answer──────────│
 │◄──Answer + Sources─│
```

---

## 6. Error Handling Design

| Scenario                         | Detection                         | Response to User                            |
|----------------------------------|-----------------------------------|---------------------------------------------|
| Ollama not running               | `ConnectionRefusedError` on query | "Ollama is not running. Start with `ollama serve`." |
| PDF has no extractable text      | Empty string from PyMuPDF         | Warning: "No text found in filename.pdf."   |
| FAISS index not found on reload  | `os.path.exists()` check          | "No saved index found. Upload PDFs first."  |
| Query before index is built      | `rag_chain is None` check         | "Please process PDFs before asking questions." |
| PDF too large (RAM issue)        | `MemoryError` catch               | "PDF too large. Try a smaller file."        |

---

## 7. Performance Design

### Bottlenecks and Mitigations

| Bottleneck              | Cause                           | Mitigation                                  |
|-------------------------|---------------------------------|---------------------------------------------|
| LLM inference latency   | Phi-3 running on CPU            | Use GPU if available; lower `k` to 3        |
| Embedding large PDFs    | All chunks embedded sequentially| Batch embedding via `encode()` batching     |
| FAISS index load time   | Large index on slow disk        | Use SSD; consider in-memory mode for small sets |

### Approximate Timings (8GB RAM, Intel i5 CPU)

| Operation                         | Estimated Time   |
|-----------------------------------|------------------|
| Extract text from 20-page PDF     | 1–3 seconds      |
| Chunk 20-page PDF                 | < 1 second       |
| Embed 200 chunks                  | 5–10 seconds     |
| FAISS index build (200 chunks)    | < 1 second       |
| Query (embed + search + LLM)      | 8–20 seconds     |

---

## 8. Deployment Design (MVP: Local)

```
User's Machine
│
├── Python 3.10+ environment
│   └── streamlit run app.py  →  http://localhost:8501
│
└── Ollama process
    └── ollama serve  →  http://localhost:11434
        └── Model: phi3:mini
```

No Docker, no nginx, no reverse proxy required for MVP. For LAN deployment (optional post-MVP):

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

This allows other devices on the same network to access the chatbot via `http://<machine-ip>:8501`.

---

## 9. Future System Design Considerations

| Enhancement                | Design Change Required                                      |
|----------------------------|-------------------------------------------------------------|
| GPU acceleration           | Change Ollama device config; switch FAISS to GPU index      |
| Multi-user support         | Add per-user namespaced FAISS indices; session authentication |
| Persistent memory          | Replace `ConversationBufferMemory` with SQLite backend      |
| Streaming responses        | Use LangChain streaming callbacks + Streamlit `st.write_stream` |
| Hybrid search              | Add BM25 keyword retriever; combine with FAISS via `EnsembleRetriever` |
| Docker deployment          | Containerise app + Ollama; expose port 8501                 |
| OCR support                | Add `pytesseract` + `pdf2image` pre-processing step         |
