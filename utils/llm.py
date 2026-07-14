import streamlit as st
from langchain_community.llms import Ollama

def get_llm():
    """
    Initializes the local LLM using Ollama.
    The model used is 'llama3.2:1b' running locally.
    
    Returns:
        The LangChain Ollama LLM instance.
    """
    # Initialize the Ollama LLM wrapper
    # Assumes the Ollama service is running locally on the default port (11434)
    llm = Ollama(
        model="llama3.2:1b",
        temperature=0.1,  # Low temperature for more factual, grounded responses
    )
    
    return llm
