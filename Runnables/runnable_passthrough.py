from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
)


prompt1 = PromptTemplate(
    template=' write a joke about {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template=' explain tyhe fallowing  joke {text}',
    input_variables=['text']
)


model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()


joke_gen_chain = RunnableSequence(prompt1 , model , parser)

parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'explanation' : RunnableSequence(prompt2 , model , parser)
})

final_chain = RunnableSequence( joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic' :  'Cricket'})

print(result)
final_chain.get_graph().print_ascii()