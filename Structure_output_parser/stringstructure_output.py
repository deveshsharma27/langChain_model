from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser



load_dotenv()

llm=HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task='text-generation'
)

model= ChatHuggingFace(llm=llm)

# 1st Prompt-> details report
template1=PromptTemplate(
    template='write a  details report on {topic}',
    input_variables=['topic']

)

# 2nd Prompt-> summary
template2=PromptTemplate(
    template='write a five line summary on the fallowing. \n  {text}',
    input_variables=['text']
)

#---structure output parser--
parser=StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result=chain.invoke({'topic' : 'black hole'})

print(result)