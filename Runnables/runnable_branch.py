

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
)
prompt1 = PromptTemplate(
    template=' write a details report on {topic}',
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template=' summarize the fallowing \n {text}',
    input_variables=['text']
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

repo_gen_chain = RunnableSequence(prompt1 | model  | parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) >300 , RunnableSequence(prompt2 | model | parser)),
     RunnablePassthrough()
)

final_chain =  RunnableSequence(repo_gen_chain | branch_chain)

result=final_chain.invoke({'topic' : 'Russia vs Ukraine War'})

print(result)
final_chain.get_graph().print_ascii()
