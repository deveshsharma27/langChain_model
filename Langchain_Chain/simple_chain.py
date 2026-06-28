from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
  

)


prompt=PromptTemplate(
    template='Generate five intresting fact about {topic}',
    input_variables=['topic']
)

model=ChatHuggingFace(llm=llm)

# --string output parser--
parser=StrOutputParser() 

chain=prompt | model | parser

result=chain.invoke({'topic' :  'cricket'})
# print(result)

chain.get_graph().print_ascii()