# Offline AI PDF Chatbot (RAG)

A completely offline, local Retrieval-Augmented Generation (RAG) chatbot using Python, Streamlit, LangChain, FAISS, and Ollama (LLaMA 3.2:1B).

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
