from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load persisted ChromaDB
vectorstore = Chroma(
    persist_directory="rag/chroma_db",
    embedding_function=embedding_model
)

# Query
query = "What is LangGraph?"

# Perform similarity search
results = vectorstore.similarity_search(query, k=3)

# Print results
for idx, doc in enumerate(results, start=1):
    print(f"\nResult {idx}:")
    print(doc.page_content)