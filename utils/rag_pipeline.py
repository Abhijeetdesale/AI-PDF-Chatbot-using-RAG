from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

def build_rag_chain(llm, vectorstore):
    """
    Constructs the LangChain RAG pipeline combining the FAISS retriever and the local LLM.
    Uses pure LCEL (LangChain Expression Language) to avoid dependency on the 'langchain' package.
    
    Args:
        llm: The initialized local LLM (e.g., Ollama).
        vectorstore: The FAISS vector store containing the document embeddings.
        
    Returns:
        The RAG retrieval chain ready to process user queries.
    """
    # 1. Configure the retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    # 2. Define the prompt template with conversation history
    system_prompt = """You are an intelligent, helpful offline AI assistant. 
Use the following pieces of retrieved context to answer the user's question. 
If you don't know the answer based on the context, just say that you don't know. 
Do not make up an answer.

Context:
{context}"""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])
    
    # 3. Helper function to format retrieved documents
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # 4. Create the document processing chain
    rag_chain_from_docs = (
        RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # 5. Construct the pure LCEL chain that supports chat history and returns sources
    # It expects an input dictionary: {"input": "user query", "chat_history": [...]}
    rag_chain_with_source = RunnablePassthrough.assign(
        context=(lambda x: retriever.invoke(x["input"]))
    ).assign(answer=rag_chain_from_docs)
    
    return rag_chain_with_source
