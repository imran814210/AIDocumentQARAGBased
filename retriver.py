from langchain_community.vectorstores import Chroma
from config import embeddings

def get_retriver():
    vectordb=Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )
    return vectordb.as_retriever(
        search_kwargs={"k":3}
    )