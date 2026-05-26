from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedding_model():
    """
    Initializes and returns the local embedding model using sentence-transformers.
    The model 'all-MiniLM-L6-v2' is downloaded once and cached locally for offline use.
    
    Returns:
        HuggingFaceEmbeddings object compatible with LangChain.
    """
    # Using a small, fast, and efficient model for local embedding
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Model kwargs: running on CPU (can be changed to 'cuda' if GPU is available)
    model_kwargs = {'device': 'cpu'}
    
    # Encode kwargs: normalize embeddings for cosine similarity
    encode_kwargs = {'normalize_embeddings': True}
    
    # Initialize the HuggingFaceEmbeddings wrapper
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    return embedding_model
