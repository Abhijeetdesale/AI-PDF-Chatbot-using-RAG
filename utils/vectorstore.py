import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List

VECTORSTORE_PATH = "vectorstore"

def process_and_save_vectorstore(chunks: List[Document], embedding_model) -> FAISS:
    """
    Creates or updates a FAISS vector store with new text chunks and saves it locally.
    
    Args:
        chunks: List of LangChain Document objects.
        embedding_model: The HuggingFace embedding model.
        
    Returns:
        The initialized or updated FAISS vector store.
    """
    if os.path.exists(os.path.join(VECTORSTORE_PATH, "index.faiss")):
        # Load existing index and append new documents
        vectorstore = FAISS.load_local(
            VECTORSTORE_PATH, 
            embedding_model, 
            allow_dangerous_deserialization=True
        )
        vectorstore.add_documents(chunks)
    else:
        # Create a new index from documents
        vectorstore = FAISS.from_documents(chunks, embedding_model)
        
    # Save the index locally to the vectorstore folder
    vectorstore.save_local(VECTORSTORE_PATH)
    
    return vectorstore

def get_vectorstore(embedding_model) -> FAISS:
    """
    Loads the existing FAISS vector store from disk.
    
    Args:
        embedding_model: The HuggingFace embedding model.
        
    Returns:
        The FAISS vector store or None if it hasn't been created yet.
    """
    if os.path.exists(os.path.join(VECTORSTORE_PATH, "index.faiss")):
        return FAISS.load_local(
            VECTORSTORE_PATH, 
            embedding_model, 
            allow_dangerous_deserialization=True
        )
    return None
