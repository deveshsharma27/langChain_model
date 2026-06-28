from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st

from langchain_core.prompts import PromptTemplate , load_prompt


load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    # max_new_tokens=128,
    temperature=0.7,
    # huggingfacehub_api_token=os.getenv("HF_TOKEN")
)

model = ChatHuggingFace(llm=llm)




st.header('Reasearch Tool')

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Select...",
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "Qwen: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)

style_input = st.selectbox(
    "Select Explanation Style",
    [
        "Beginner-Friendly",
        "Technical",
        "Code-Oriented",
        "Mathematical"
    ]
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)"
    ]
)


#template 
template=load_prompt('template.json')

# fill the placeholder

#chain.............
chain =template | model
result=chain.invoke({
    
        'paper_input' : paper_input,
        'style_input' : style_input,
        'length_input' : length_input 
})


# prompt=template.invoke(
#     {
#         'paper_input' : paper_input,
#         'style_input' : style_input,
#         'length_input' : length_input
#     }
# )

if st.button('Summerize'):
    #  result=model.invoke(prompt)
     st.write(result.content)
