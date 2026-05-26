# Offline AI PDF Chatbot (RAG)

A completely offline, local Retrieval-Augmented Generation (RAG) chatbot using Python, Streamlit, LangChain, FAISS, and Ollama (LLaMA 3.2:1B).

# Offline AI PDF Chatbot using RAG

An Offline AI-powered PDF Chatbot built using Retrieval-Augmented Generation (RAG), LangChain, FAISS, Streamlit, and Ollama Local LLMs. The project allows users to upload PDF documents and ask contextual questions from the document content without requiring any cloud API or internet dependency.

The system extracts text from PDF files, splits the content into smaller chunks, generates embeddings using Sentence Transformers, stores vector embeddings in FAISS, and retrieves the most relevant context for user queries using semantic search. Responses are generated locally through Ollama-integrated Large Language Models (LLMs), ensuring secure and privacy-focused document processing.

## Features

* Offline AI PDF Question Answering
* Retrieval-Augmented Generation (RAG)
* PDF Text Extraction using PyMuPDF
* Semantic Search with FAISS
* Local LLM Integration using Ollama
* Streamlit-based Interactive Chat UI
* Embeddings using Sentence Transformers
* Source Citation Support
* Fully Offline & Privacy-Focused System

## Technologies Used

* Python
* Streamlit
* LangChain
* FAISS
* Ollama
* Sentence Transformers
* PyMuPDF
* Local LLM Models (llama3.2:1b)

## Learning Outcomes

This project helped in understanding:

* Generative AI & Large Language Models (LLMs)
* Retrieval-Augmented Generation (RAG)
* Vector Databases & Semantic Search
* Local AI Model Deployment
* Streamlit UI Development
* AI Pipeline Integration & Debugging

The project was developed as part of a Generative AI & LLM Internship at Ands Network Pvt. Ltd.


## Setup Instructions

1. **Prerequisites**:
   - Python 3.10+
   - Ollama installed natively on your system

2. **Clone/Download the repository**:
   Navigate to the project folder.

3. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   ```

4. **Activate the Virtual Environment**:
   - Windows:
     ```bash
     .\venv\Scripts\activate
     ```
   - Mac/Linux:
     ```bash
     source venv/bin/activate
     ```

5. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

6. **Pull the LLM Model**:
   Ensure Ollama is running, then pull the llama3.2:1b model:
   ```bash
   ollama pull llama3.2:1b
   ```

7. **Run the Application**:
   ```bash
   streamlit run app.py
   ```
