from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import  PromptTemplate

from dotenv import load_dotenv 
load_dotenv()

llm= HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task='text-generation',
        temperature=0.3
)
model=ChatHuggingFace(llm=llm)

parser =  StrOutputParser()

prompt = PromptTemplate(
    template='Question {questions}  to answers from the the following  \n {text}',
    input_variables=['questions','text']
)

url = 'https://intellipaat.com/blog/interview-question/oops-interview-questions/'
 
loader = WebBaseLoader(url)

docs = loader.load()

print(len(docs))
# print(docs[0].page_content)

chain =  prompt | model | parser 
print(chain.invoke({'questions' : ' what is polymorphizms ? in oops', 'text' : docs[0].page_content}))



