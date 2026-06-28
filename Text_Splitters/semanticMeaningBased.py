from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Initialize embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create semantic chunker
text_splitter = SemanticChunker(
    embedding,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)

sample = """
Agriculture is the backbone of the Indian economy and provides livelihood to millions of people across the country.
India is one of the world's largest producers of crops such as rice, wheat, sugarcane, and cotton.
The IPL has become one of the world's most popular T20 cricket leagues, attracting top talent from across the globe.

A black hole is a region in space where gravity is so strong that nothing, not even light, can escape from it.
Scientists study black holes to better understand gravity, space, and the evolution of the universe.
"""

# create semnatic chunks---
docs = text_splitter.create_documents([sample])

for i , doc in enumerate(docs, start=1):
    print(f"\n--- Chunk {i} ---")
    print(doc.page_content)