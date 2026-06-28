from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate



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

#unstructure output----
prompt1=template1.invoke({'topic' : 'black hole'})

result=model.invoke(prompt1)

prompt2=template2.invoke({'text' : result.content})

result1=model.invoke(prompt2)

print(result1.content)



 
