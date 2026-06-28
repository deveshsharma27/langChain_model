from langchain_core.prompts import ChatPromptTemplate

Chat_template=ChatPromptTemplate(
[
    ('system', 'you are a very helpful  {domain} expert'),
    ('human', 'explain in  simple terms . what is {topic}')
]
)

prompt=Chat_template.invoke({'domain' : ' cricket' , 'topic' : 'Red ball' })

print(prompt)
