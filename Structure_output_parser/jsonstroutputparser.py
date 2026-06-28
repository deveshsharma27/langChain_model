from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser



load_dotenv()

llm=HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task='text-generation'
)

model= ChatHuggingFace(llm=llm)

parser=JsonOutputParser()

# 1st Prompt-> details report
template1=PromptTemplate(
    template='give me 5 fact about {topic} \n  {format_instructions}',
    input_variables=['topic'],
    partial_variables={'format_instructions' :parser.get_format_instructions() } #--return json format
)

# prompt=template1.format()

# result=model.invoke(prompt)

# final_result=parser.parse(result.content)

# print(final_result)
# print(type(final_result))

#--using chain ----
chain=template1 | model | parser

result=chain.invoke({'topic' : 'black hole'})

print(result)


