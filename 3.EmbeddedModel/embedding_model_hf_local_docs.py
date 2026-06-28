from langchain_huggingface import HuggingFaceEmbeddings

embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents= [
    "Delhi is the capital Of India"
    "Kolkata is the Capital of West Bengal"
    "Banglore is the silicon valley of India"
]

vector=embedding.embed_documents(documents)

print(str(vector))