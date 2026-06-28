from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

docs = [
    Document(
        page_content="MS Dhoni led Chennai Super Kings to many IPL titles.",
        metadata={"team": "Chennai Super Kings"}
    ),
    Document(
        page_content="Virat Kohli is one of the greatest IPL batsmen.",
        metadata={"team": "Royal Challengers Bangalore"}
    )
]

vector_store = QdrantVectorStore.from_documents(
    docs,
    embedding,
    path="./qdrant_db",
    collection_name="sample"
)

result = vector_store.similarity_search(
    "Dhoni",
    k=1
)

print(result)

