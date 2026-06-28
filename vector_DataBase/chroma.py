from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# Initialize embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create LangChain documents for IPL players

doc1 = Document(
    page_content="""Virat Kohli is one of the most successful and consistent batsmen in IPL history.
    Known for his aggressive batting style and record-breaking performances,
    he has been a key player for Royal Challengers Bangalore.""",
    metadata={"team": "Royal Challengers Bangalore"}
)

doc2 = Document(
    page_content="""Rohit Sharma is one of the most successful captains in IPL history,
    leading Mumbai Indians to multiple IPL titles. He is known for his elegant batting
    and leadership skills.""",
    metadata={"team": "Mumbai Indians"}
)

doc3 = Document(
    page_content="""MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings
    to several IPL championships. He is admired for his finishing abilities,
    wicketkeeping skills, and calm decision-making.""",
    metadata={"team": "Chennai Super Kings"}
)

doc4 = Document(
    page_content="""Jasprit Bumrah is regarded as one of the best fast bowlers in T20 cricket.
    Playing for Mumbai Indians, he is known for his deadly yorkers and exceptional
    death-over bowling.""",
    metadata={"team": "Mumbai Indians"}
)

doc5 = Document(
    page_content="""Ravindra Jadeja is a world-class all-rounder representing Chennai Super Kings.
    He contributes with both bat and ball and is also one of the finest fielders in cricket.""",
    metadata={"team": "Chennai Super Kings"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

vector_store = Chroma(
    collection_name='sample',
    persist_directory='chroma_db',
    embedding_function =  embedding
)

# Add Documents----
# vector_store.add_documents(docs)
# view documnets--
# data=vector_store.get(include=['embeddings','documents' , 'metadatas'])
# print(data)

# search documents--

# result = vector_store.similarity_search(
#     query='who is among the best bowler?',
#     k=1
# )
# print(result)

#search with score---
# result = vector_store.similarity_search_with_score(
#     query='who is among the best bowler?',
#     k=2
# )
# print(result)


  
#meta-data filterings--
# meta-data filterings--

print("Total Docs :", vector_store._collection.count())

data = vector_store.get(include=["metadatas"])

for meta in data["metadatas"]:
    print(meta)

result = vector_store.similarity_search_with_score(
    query="MS Dhoni",
    filter={"team": "Chennai Super Kings"}   # Exact match
)

print(result)