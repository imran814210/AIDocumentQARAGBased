from langchain.chat_models import init_chat_model
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.embeddings import HuggingFaceBgeEmbeddings
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

llm = init_chat_model(
    "llama-3.1-8b-instant",
    model_provider="groq",
    temperature=1.0,
)

embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"device": "cpu"},  # use "cuda" if GPU available
    encode_kwargs={"normalize_embeddings": True}
)