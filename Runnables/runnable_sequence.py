from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from langchain_core.runnables import RunnableSequence

load_dotenv()



prompt1 = PromptTemplate(
    template='Write a Joke about {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template =  'explain the fallowing joke {text}',
    input_variables=['text']
)

model=ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
   max_output_tokens=1000
)

parser = StrOutputParser()

chain = RunnableSequence(prompt1 , model ,parser , prompt2 , model , parser)

result= chain.invoke({'topic' : 'AI'})
print(result)
