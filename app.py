import streamlit as st
from utils.pdf_reader import extract_text_from_pdfs
from utils.chunking import chunk_text

def main():
    st.set_page_config(page_title="Offline RAG Chatbot", page_icon="🤖", layout="wide")
    
    st.title("🤖 Offline AI PDF Chatbot")
    st.markdown("### Powered by RAG, FAISS, and Ollama (LLaMA 3.2:1B)")
    
    with st.sidebar:
        st.header("Document Upload")
        uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
        if st.button("Process Documents"):
            if uploaded_files:
                with st.spinner("Extracting text from PDFs..."):
                    try:
                        extracted_docs = extract_text_from_pdfs(uploaded_files)
                        st.success(f"Successfully extracted text from {len(uploaded_files)} document(s). ({len(extracted_docs)} pages total)")
                        
                        # Chunk the extracted text
                        with st.spinner("Chunking text..."):
                            chunks = chunk_text(extracted_docs)
                            st.success(f"Generated {len(chunks)} text chunks.")
                            
                        # Initialize Embedding Model
                        with st.spinner("Initializing embedding model..."):
                            from utils.embeddings import get_embedding_model
                            embedding_model = get_embedding_model()
                            st.success("Embedding model loaded successfully.")
                            
                        # Build Vectorstore
                        with st.spinner("Building FAISS vector database..."):
                            from utils.vectorstore import process_and_save_vectorstore
                            vectorstore = process_and_save_vectorstore(chunks, embedding_model)
                            st.success("FAISS vector database updated and saved locally.")
                            
                        # Initialize LLM and RAG Pipeline
                        with st.spinner("Initializing local LLM (Ollama) and RAG pipeline..."):
                            from utils.llm import get_llm
                            from utils.rag_pipeline import build_rag_chain
                            
                            llm = get_llm()
                            rag_chain = build_rag_chain(llm, vectorstore)
                            st.success("RAG Pipeline is ready!")
                            
                        # Storing in session state for future phases
                        st.session_state["extracted_docs"] = extracted_docs
                        st.session_state["chunks"] = chunks
                        st.session_state["vectorstore"] = vectorstore
                        st.session_state["rag_chain"] = rag_chain
                    except Exception as e:
                        st.error(f"Error processing documents: {str(e)}")
            else:
                st.warning("Please upload at least one PDF file.")
                
    st.header("Chat Interface")
    
    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("📚 View Source Citations"):
                    for i, doc in enumerate(message["sources"]):
                        source_file = doc.metadata.get("source", "Unknown")
                        page_num = doc.metadata.get("page", "Unknown")
                        st.markdown(f"**Source {i+1}**: `{source_file}` (Page {page_num})")
                        st.info(doc.page_content)

    # React to user input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Check if RAG pipeline is ready
        if "rag_chain" in st.session_state:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        # Call the RAG pipeline
                        result = st.session_state["rag_chain"].invoke(prompt)
                        answer = result["answer"]
                        sources = result["context"]
                        
                        st.markdown(answer)
                        
                        # Display Source Citations
                        with st.expander("📚 View Source Citations"):
                            for i, doc in enumerate(sources):
                                source_file = doc.metadata.get("source", "Unknown")
                                page_num = doc.metadata.get("page", "Unknown")
                                st.markdown(f"**Source {i+1}**: `{source_file}` (Page {page_num})")
                                st.info(doc.page_content)
                        
                        # Add assistant response to chat history
                        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                    except Exception as e:
                        st.error(f"Error generating answer: {str(e)}")
        else:
            with st.chat_message("assistant"):
                warning_msg = "Please upload and process a document first so I have context to answer your questions!"
                st.warning(warning_msg)
                st.session_state.messages.append({"role": "assistant", "content": warning_msg})

if __name__ == "__main__":
    main()
