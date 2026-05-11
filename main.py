from fastapi import FastAPI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

app = FastAPI()

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector database
vectorstore = Chroma(
    persist_directory="rag/chroma_db",
    embedding_function=embedding_model
)

@app.get("/")
def home():
    return {"message": "Research Agent API Running"}

@app.get("/search")
def search(query: str):
    results = vectorstore.similarity_search(query, k=3)

    response = []

    for doc in results:
        response.append(doc.page_content)

    return {
        "query": query,
        "results": response
    }