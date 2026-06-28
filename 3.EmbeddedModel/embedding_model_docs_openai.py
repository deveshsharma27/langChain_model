from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

documents= [
    "Delhi is the capital Of India"
    "Kolkata is the Capital of West Bengal"
    "Banglore is the silicon valley of India"
]

embedding=OpenAIEmbeddings(model='text-embedding', dimensions=32)
result=embedding.embed_documents(documents)

print(str(result))