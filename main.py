import os
from dotenv import load_dotenv

from fastapi import FastAPI
from groq import Groq

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI()

# Initialize Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Embedding model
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

@app.get("/ask")
def ask(query: str):

    # Retrieve relevant documents
    docs = vectorstore.similarity_search(query, k=3)

    # Combine retrieved context
    context = "\n\n".join([doc.page_content for doc in docs])

    # Build prompt
    prompt = f"""
    You are an AI research assistant.

    Use ONLY the provided context to answer the question.

    Context:
    {context}

    Question:
    {query}
    """

    # Generate response from LLM
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    answer = completion.choices[0].message.content

    return {
        "query": query,
        "answer": answer,
        "retrieved_context": context
    }