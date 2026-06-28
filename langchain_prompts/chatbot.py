from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv 
from langchain_core.messages import HumanMessage , AIMessage , SystemMessage


import streamlit as st
load_dotenv()

from langchain_core.prompts import PromptTemplate , load_prompt

llm=HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task='text-generation',
        temperature=0.7

)

model=ChatHuggingFace(llm=llm)


#chatbot......

chat_history=[
      SystemMessage(content='You are a very helpful AI Assistent')
]

while True:
    user_input=input('You :')
    chat_history.append(HumanMessage(content=user_input))

    if user_input == 'exit' :
           break
    
    
    result=model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))


    print("AI :",  result.content)

    # print(chat_history)

