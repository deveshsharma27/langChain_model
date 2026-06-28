from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_core.messages import HumanMessage
# chat template
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful customer support agent"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}")
])

chat_history= []

# load chat history
with open('chat_history.txt') as f:
    chat_history.extend(f.readlines())

# create Prompts
with open("chat_history.txt", "r") as f:
    for line in f:
        chat_history.append(HumanMessage(content=line.strip()))

# Create Prompt
prompt = chat_template.invoke({
    "chat_history": chat_history,
    "query": "What is my order status?"
})

print(prompt)