# MVP Technical Document — Offline AI PDF Chatbot (RAG)

**Project:** Offline AI PDF Chatbot using Retrieval-Augmented Generation  
**Version:** 1.0 (MVP)  
**Stack:** Python · LangChain · PyMuPDF · SentenceTransformers · FAISS · Ollama (Phi-3 Mini) · Streamlit

---

## Purpose of This Document

This document defines the Minimum Viable Product (MVP) scope, implementation details, environment setup, and file-by-file code specifications needed to build and run the offline RAG chatbot. It is the developer's implementation reference.

---

## MVP Scope

The MVP delivers a working offline chatbot that:

1. Accepts one or multiple PDF uploads via a local web UI
2. Extracts, chunks, and indexes text into a local FAISS vector store
3. Accepts natural language questions from the user
4. Retrieves semantically relevant context chunks from the index
5. Generates accurate, context-grounded answers using a local LLM (Phi-3 Mini via Ollama)
6. Displays answers with source citations in a chat interface
7. Maintains conversation history within a session

**Out of MVP Scope:**
- OCR for scanned PDFs
- Voice input
- Multi-language support
- Docker deployment
- Persistent cross-session memory
- Agentic or multi-step reasoning

---

## Environment Setup

### Prerequisites

| Tool        | Version    | Install Command                          |
|-------------|------------|------------------------------------------|
| Python      | 3.10+      | https://python.org                       |
| pip         | latest     | `python -m pip install --upgrade pip`    |
| Ollama      | latest     | https://ollama.com/download              |
| Phi-3 Mini  | via Ollama | `ollama pull phi3:mini`                  |

### Python Dependencies (`requirements.txt`)

```
streamlit>=1.32.0
langchain>=0.1.20
langchain-community>=0.0.38
sentence-transformers>=2.7.0
faiss-cpu>=1.8.0
pymupdf>=1.23.0
```

Install with:
```bash
pip install -r requirements.txt
```

### Start Ollama Server

Ollama must be running before launching the app:
```bash
ollama serve
# In another terminal:
ollama pull phi3:mini
```

---

## File-by-File Implementation

---

### `utils/pdf_reader.py`

**Purpose:** Extract raw text from uploaded PDF files using PyMuPDF.

```python
import fitz  # PyMuPDF

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    doc.close()
    return full_text


def extract_texts_from_pdfs(pdf_paths: list[str]) -> dict[str, str]:
    """Extract text from multiple PDFs. Returns {filename: text}."""
    return {path: extract_text_from_pdf(path) for path in pdf_paths}
```

**Notes:**
- `fitz.open()` handles most PDF encodings natively.
- Returns plain strings; cleaning happens in the chunking layer.
- No internet access required at any point.

---

### `utils/chunking.py`

**Purpose:** Split raw text into overlapping chunks suitable for embedding.

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


def chunk_text(text: str, source_name: str = "document") -> list[Document]:
    """Split text into overlapping chunks with source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_text(text)
    return [
        Document(page_content=chunk, metadata={"source": source_name})
        for chunk in chunks
    ]


def chunk_multiple_documents(doc_texts: dict[str, str]) -> list[Document]:
    """Chunk multiple documents. doc_texts = {filename: text}."""
    all_chunks = []
    for filename, text in doc_texts.items():
        all_chunks.extend(chunk_text(text, source_name=filename))
    return all_chunks
```

**Chunking Parameters Rationale:**

| Parameter    | Value | Reason                                        |
|--------------|-------|-----------------------------------------------|
| chunk_size   | 800   | Fits comfortably in Phi-3 Mini context window |
| chunk_overlap| 100   | Prevents context loss at chunk boundaries     |

---

### `utils/embeddings.py`

**Purpose:** Load the offline embedding model and return a LangChain-compatible embedder.

```python
from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Load all-MiniLM-L6-v2 as a LangChain embedding model (fully offline)."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
```

**Notes:**
- Model weights are automatically cached to `~/.cache/huggingface/` on first use.
- After initial download, it runs 100% offline.
- `normalize_embeddings=True` ensures cosine similarity is equivalent to dot product in FAISS.

---

### `utils/rag_pipeline.py`

**Purpose:** Build the LangChain RetrievalQA chain connecting FAISS and Ollama.

```python
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory

PROMPT_TEMPLATE = """
You are a helpful assistant that answers questions based strictly on the provided context from uploaded documents.
If the answer is not found in the context, say "I could not find relevant information in the uploaded documents."
Do not make up answers.

Context:
{context}

Question: {question}

Answer:
"""


def build_rag_chain(vectorstore: FAISS):
    """Build and return a RetrievalQA chain using local Ollama LLM."""
    llm = Ollama(model="phi3:mini", temperature=0.1)

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    return chain


def query_rag(chain, question: str) -> dict:
    """Run a query through the RAG chain. Returns answer + sources."""
    result = chain.invoke({"query": question})
    return {
        "answer": result["result"],
        "sources": [doc.metadata["source"] for doc in result["source_documents"]]
    }
```

**LLM Parameters:**

| Parameter   | Value | Reason                                          |
|-------------|-------|-------------------------------------------------|
| model       | phi3:mini | Lightweight, accurate, good for RAG        |
| temperature | 0.1   | Low randomness for factual document Q&A         |
| k (chunks)  | 4     | Retrieves 4 most relevant chunks per query      |
| chain_type  | stuff | Concatenates all chunks into a single prompt    |

---

### `app.py`

**Purpose:** Streamlit application — the user-facing interface.

```python
import os
import streamlit as st
from langchain_community.vectorstores import FAISS

from utils.pdf_reader import extract_texts_from_pdfs
from utils.chunking import chunk_multiple_documents
from utils.embeddings import get_embedding_model
from utils.rag_pipeline import build_rag_chain, query_rag

VECTORSTORE_PATH = "vectorstore"

st.set_page_config(page_title="Offline PDF Chatbot", page_icon="📄")
st.title("📄 Offline AI PDF Chatbot")
st.caption("Ask questions about your uploaded PDFs — fully offline, no API keys needed.")

# ── Session State ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

# ── Sidebar: PDF Upload ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF files", type="pdf", accept_multiple_files=True
    )

    if st.button("Process PDFs") and uploaded_files:
        os.makedirs("pdfs", exist_ok=True)
        os.makedirs(VECTORSTORE_PATH, exist_ok=True)

        saved_paths = []
        for file in uploaded_files:
            path = os.path.join("pdfs", file.name)
            with open(path, "wb") as f:
                f.write(file.read())
            saved_paths.append(path)

        with st.spinner("Extracting and indexing PDFs..."):
            doc_texts = extract_texts_from_pdfs(saved_paths)
            chunks = chunk_multiple_documents(doc_texts)
            embeddings = get_embedding_model()
            vectorstore = FAISS.from_documents(chunks, embeddings)
            vectorstore.save_local(VECTORSTORE_PATH)
            st.session_state.rag_chain = build_rag_chain(vectorstore)

        st.success(f"Indexed {len(chunks)} chunks from {len(saved_paths)} PDF(s).")

    if st.button("Load Existing Index"):
        if os.path.exists(VECTORSTORE_PATH):
            embeddings = get_embedding_model()
            vectorstore = FAISS.load_local(
                VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True
            )
            st.session_state.rag_chain = build_rag_chain(vectorstore)
            st.success("Index loaded successfully.")
        else:
            st.warning("No saved index found. Please upload and process PDFs first.")

# ── Chat Interface ────────────────────────────────────────────────────────────
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask a question about your PDFs...")

if user_input:
    if st.session_state.rag_chain is None:
        st.warning("Please upload and process PDFs first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = query_rag(st.session_state.rag_chain, user_input)
                answer = result["answer"]
                sources = list(set(result["sources"]))

            st.markdown(answer)
            if sources:
                st.caption(f"Sources: {', '.join(sources)}")

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
```

---

## Running the Application

```bash
# 1. Ensure Ollama is serving
ollama serve

# 2. Launch the Streamlit app
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Known MVP Limitations

| Limitation                    | Impact                                    | Future Fix                          |
|-------------------------------|-------------------------------------------|-------------------------------------|
| No OCR                        | Scanned/image PDFs return no text         | Add Tesseract OCR                   |
| Session-only memory           | Chat history clears on refresh            | SQLite-backed memory                |
| CPU-only inference            | Slower responses on large models          | GPU support via Ollama              |
| Single FAISS index            | All PDFs share one index                  | Per-document namespace              |
| No streaming output           | Answer appears all at once                | LangChain streaming callbacks       |
