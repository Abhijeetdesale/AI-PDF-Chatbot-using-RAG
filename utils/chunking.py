from typing import List, Dict
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

def chunk_text(extracted_docs: List[Dict]) -> List[Document]:
    """
    Splits the extracted text into manageable chunks for the embedding model.
    
    Args:
        extracted_docs: List of dicts containing "filename", "page", and "text".
        
    Returns:
        A list of LangChain Document objects with associated metadata.
    """
    # Initialize the RecursiveCharacterTextSplitter with the specified parameters
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = []
    
    for doc in extracted_docs:
        # Create a LangChain Document for each page
        lc_document = Document(
            page_content=doc["text"],
            metadata={
                "source": doc["filename"],
                "page": doc["page"]
            }
        )
        
        # Split the document into chunks
        page_chunks = text_splitter.split_documents([lc_document])
        chunks.extend(page_chunks)
        
    return chunks
