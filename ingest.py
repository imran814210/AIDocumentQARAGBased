import os
from config import embeddings  # fixed typo
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import Chroma
# from langchain_core.vectorstores import Chroma
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings

def ingest_pdf(file_path):
    # Ensure 'db' directory exists
    os.makedirs("db", exist_ok=True)  # ✅ create folder if not exists

    # Load PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.split_documents(documents)

    # Create vectorstore with embeddings
    vectordb = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory="db"
    )
    vectordb.persist()  # save DB

    return "PDF Processed successfully"