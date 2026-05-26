# Product Requirements Document (PRD)
## Offline AI PDF Chatbot using Retrieval-Augmented Generation

**Version:** 1.0  
**Status:** MVP  
**Author:** Project Team  
**Last Updated:** 2025

---

## 1. Executive Summary

Students, researchers, and professionals frequently work with sensitive documents — research papers, legal contracts, internal reports, and confidential records — where uploading files to cloud AI services raises serious privacy concerns. Existing AI chat tools (ChatGPT, Gemini, Claude) all require internet access and transmit user data to remote servers.

This product is a **fully offline AI PDF chatbot** that runs entirely on a local machine. Users can upload PDF documents and have natural language conversations about them — with zero data leaving their device, zero API costs, and no internet dependency.

---

## 2. Problem Statement

### Pain Points

- Professionals cannot use cloud AI tools for confidential documents due to data privacy and compliance requirements.
- Students and researchers in bandwidth-limited environments cannot rely on cloud-dependent tools.
- API-based AI tools incur ongoing usage costs that are prohibitive for individuals or small teams.
- Uploading sensitive files (medical records, legal documents, internal memos) to third-party AI services carries data breach risk.

### Gap in Market

There is no widely accessible, easy-to-deploy, fully offline PDF question-answering tool with a modern chat interface built on open-source AI.

---

## 3. Goals & Objectives

### Primary Goals

- Enable users to ask natural language questions about their PDF documents and get accurate, contextual answers.
- Operate 100% offline with no internet, no cloud API, and no data egress.
- Be accessible to non-technical users via a simple web interface.

### Secondary Goals

- Provide source citations so users can verify answers.
- Support multiple PDFs simultaneously.
- Maintain conversation context across multiple turns in a session.

### Success Criteria

| Metric                              | Target                             |
|-------------------------------------|------------------------------------|
| Correct answer rate (test PDFs)     | ≥ 80% on factual Q&A               |
| PDF processing time (10 pages)      | ≤ 30 seconds                       |
| Query response time                 | ≤ 15 seconds on recommended hardware |
| Internet required at runtime        | Zero                               |
| Data sent to external servers       | Zero                               |
| API cost per query                  | $0.00                              |

---

## 4. Target Users

### Primary Users

**Students & Researchers**
- Use case: Ask questions about research papers, lecture notes, and textbooks.
- Pain: Cannot afford API costs; need privacy for unpublished work.

**Professionals (Legal, Medical, Finance)**
- Use case: Query internal documents, contracts, and reports without cloud exposure.
- Pain: Regulatory compliance prevents use of cloud AI (HIPAA, GDPR, etc.).

**Enterprises & Institutions**
- Use case: Deploy an internal knowledge base assistant on a LAN.
- Pain: Data security policies prohibit external API usage.

### Secondary Users

**Developers / AI Enthusiasts**
- Use case: Learn RAG, LangChain, and local LLM deployment.
- Pain: Want a real, working project to study and extend.

---

## 5. User Stories

### Must Have (MVP)

| ID   | User Story                                                                                        | Priority |
|------|---------------------------------------------------------------------------------------------------|----------|
| US-01 | As a user, I can upload one or more PDF files through the web interface.                        | P0       |
| US-02 | As a user, I can type a question and receive an answer based on the content of my PDFs.         | P0       |
| US-03 | As a user, I can see which PDF(s) the answer was sourced from.                                  | P0       |
| US-04 | As a user, the system works without any internet connection after initial setup.                 | P0       |
| US-05 | As a user, I can ask follow-up questions and the system maintains context within the session.   | P1       |
| US-06 | As a user, I can reload a previously indexed PDF set without re-uploading.                      | P1       |

### Should Have (Post-MVP)

| ID   | User Story                                                                                        | Priority |
|------|---------------------------------------------------------------------------------------------------|----------|
| US-07 | As a user, I can get a one-paragraph summary of any uploaded PDF.                               | P2       |
| US-08 | As a user, the system handles scanned PDFs using OCR.                                            | P2       |
| US-09 | As a user, I can use the system in my local language (Hindi, French, etc.).                      | P3       |
| US-10 | As a user, I can access the chatbot from other devices on my home/office network.               | P3       |

---

## 6. Functional Requirements

### FR-01: PDF Ingestion

- The system shall accept PDF file uploads via the UI.
- The system shall support multiple PDFs in a single session.
- The system shall extract text from all pages of each uploaded PDF.
- The system shall clean and normalize extracted text before processing.
- The system shall chunk text into segments of 800 characters with 100-character overlap.

### FR-02: Embedding & Indexing

- The system shall generate vector embeddings for all text chunks using a local model.
- The system shall store embeddings in a FAISS vector index persisted to local disk.
- The system shall associate each chunk with its source filename as metadata.

### FR-03: Question Answering

- The system shall accept natural language questions from the user.
- The system shall embed the question using the same local model used for indexing.
- The system shall retrieve the top 4 most semantically similar chunks from the FAISS index.
- The system shall construct a prompt combining retrieved context and the user's question.
- The system shall generate an answer using a local LLM (Phi-3 Mini via Ollama).
- The system shall return the answer along with source document citations.

### FR-04: Chat Interface

- The system shall display a persistent chat history within the current session.
- The system shall show user messages and assistant responses in a threaded view.
- The system shall display source citations below each assistant response.
- The system shall provide a sidebar for PDF management and index operations.

### FR-05: Offline Operation

- The system shall not make any network requests during normal operation after setup.
- All models (embedding and LLM) shall be served locally.
- The FAISS index shall be stored and read from the local filesystem.

---

## 7. Non-Functional Requirements

### Performance

- PDF ingestion (10-page document): complete within 30 seconds on minimum hardware.
- Query response time: ≤ 15 seconds on recommended hardware (16GB RAM).
- Embedding generation: ≤ 5 seconds per 100 chunks.

### Privacy & Security

- No data shall be transmitted outside the local machine during operation.
- Uploaded PDFs shall be stored only in the local `pdfs/` directory.
- No logging of user queries to external services.

### Reliability

- The system shall handle malformed or empty PDFs gracefully with an error message.
- The system shall not crash if Ollama is not running; it shall display a clear error.
- The FAISS index shall be restorable after application restart.

### Usability

- A non-technical user shall be able to upload PDFs and receive answers within 5 minutes of first launch.
- Error messages shall be written in plain English, not stack traces.

### Portability

- The system shall run on Windows 10+, macOS 12+, and Ubuntu 20.04+.
- The system shall not require a GPU (GPU optional for performance).

---

## 8. Technical Constraints

- LLM must be served via Ollama on `localhost:11434`.
- Embedding model must be `all-MiniLM-L6-v2` from sentence-transformers.
- Vector store must use FAISS with local persistence.
- Backend language is Python 3.10+.
- Frontend is Streamlit only (no React, no separate backend server).

---

## 9. Out of Scope (MVP)

- Real-time document collaboration
- User authentication or multi-user support
- Cloud or remote deployment
- Integration with cloud storage (Google Drive, Dropbox)
- OCR for scanned PDFs
- Image or table extraction from PDFs
- Streaming token-by-token LLM output
- Mobile application

---

## 10. Feature Prioritization (MoSCoW)

| Feature                         | Priority     |
|---------------------------------|--------------|
| PDF upload and text extraction  | Must Have    |
| FAISS vector indexing           | Must Have    |
| Offline Q&A via Ollama          | Must Have    |
| Source citation display         | Must Have    |
| Multi-PDF support               | Must Have    |
| Session conversation memory     | Should Have  |
| Persistent index reload         | Should Have  |
| Document summarization          | Could Have   |
| OCR for scanned PDFs            | Won't Have (MVP) |
| Multi-language support          | Won't Have (MVP) |
| Docker deployment               | Won't Have (MVP) |

---

## 11. Risks & Mitigations

| Risk                                           | Likelihood | Impact | Mitigation                                         |
|------------------------------------------------|------------|--------|----------------------------------------------------|
| Ollama not running when user starts app        | High       | High   | Detect connection failure and show clear error     |
| Low-RAM machine cannot run Phi-3 Mini          | Medium     | High   | Document minimum requirements; suggest TinyLlama   |
| Poor PDF quality leads to bad extraction       | Medium     | Medium | Warn user if extracted text is < 100 characters    |
| FAISS index corruption on force-quit           | Low        | Medium | Rebuild index on each new PDF upload session       |
| Embedding model download fails (first run)     | Low        | High   | Document offline model caching steps in README     |

---

## 12. Launch Checklist (MVP)

- [ ] All five core Python modules implemented (`app.py`, `pdf_reader.py`, `chunking.py`, `embeddings.py`, `rag_pipeline.py`)
- [ ] `requirements.txt` complete and tested
- [ ] Ollama installed and `phi3:mini` model pulled
- [ ] FAISS index saves and loads correctly
- [ ] Chat UI displays history and source citations
- [ ] Multi-PDF upload tested
- [ ] Tested on machine with 8GB RAM
- [ ] README written with setup and run instructions
