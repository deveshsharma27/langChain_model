
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import  RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import  BaseModel , Field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

model= ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
)

parser= StrOutputParser()

class Feedback(BaseModel):
    sentiment : Literal['Positive' , 'Negative'] = Field(description='Give the Sentiment of the Feedback')

parser2 = PydanticOutputParser(pydantic_object=Feedback)    


prompt1=PromptTemplate(
    template='classify the sentiment of the fallowing feedback into positive or negative  \n {feedback} \n {format_instruction}',

    input_variables=['feedback'],
    partial_variables = {'format_instruction': parser2.get_format_instructions()}
)
 
classification_chain = prompt1 | model | parser2

prompt2 = PromptTemplate(
    template='Write an appropriate response to this Positive feedback \n {feedback}',
    input_variables=['feedback']
)
prompt3 = PromptTemplate(
    template='Write an appropriate response to this Negative feedback \n {feedback}',
    input_variables=['feedback']
)

branch_chain=RunnableBranch(
    (lambda x:x.sentiment == 'Positive' , prompt2 | model |parser ),
    (lambda x:x.sentiment == 'Negative' , prompt3 | model |parser ),
    RunnableLambda(lambda x: "could not find feedback")
)

chain =  classification_chain | branch_chain

result=chain.invoke({'feedback' : 'this is the wonderfool smartphone'})
print(result)

chain.get_graph().print_ascii()