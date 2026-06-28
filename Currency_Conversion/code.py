from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.tools import tool, InjectedToolArg
from typing import Annotated
from langchain_core.messages import HumanMessage
import requests
import json
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    # max_new_tokens=128,
    temperature=0.5,
    # huggingfacehub_api_token=os.getenv("HF_TOKEN")
)

model = ChatHuggingFace(llm=llm)
model.invoke('what is LoP in India at current time')



# Tools Calling in Langchain---

# 1->Tool create
@tool
def get_conversion_factor(base_currency : str, target_currency:str)->float:
    """ This Fuction Fetch the currrency Conversion Factor form  Given the Base Currency and Target Currency """
    url = f'https://v6.exchangerate-api.com/v6/56956b3cfe501606c12c47cb/pair/{base_currency}/{target_currency}'
    response = requests.get(url)
    response.raise_for_status()
    return response.json()

@tool
def convert(base_currency_value: int, conversion_rate:Annotated[float, InjectedToolArg]) -> float:
    """Given a currency Conversion Rate for this Function and calculate the Target currency in give Base currency Value"""
    return base_currency_value * conversion_rate



get_conversion_factor.invoke({'base_currency' :  'USD' , 'target_currency' : 'INR'})
convert.invoke({'base_currency_value' : 10 , 'conversion_rate': 94.6734})


# Tool Bindings--->
model_with_tools = model.bind_tools([get_conversion_factor, convert])



messages  =  [HumanMessage('what is conversion Factor between USD and INR , ans based on can you convert 10 usd into inr')]
ai_message =  model_with_tools.invoke(messages)



messages.append(ai_message)


for tool_call in ai_message.tool_calls:

    if tool_call['name'] == 'get_conversion_factor':

        tool_message1 = get_conversion_factor.invoke(
            tool_call['args']
        )

        conversion_rate = tool_message1['conversion_rate']

        print("Rate:", conversion_rate)



    if tool_call['name'] == 'convert':

        tool_call['args']['conversion_rate'] = conversion_rate

        tool_message2 = convert.invoke(
            tool_call['args']
        )

        print("Converted Amount:", tool_message2)
