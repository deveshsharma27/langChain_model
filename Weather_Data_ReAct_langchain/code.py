from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.tools import DuckDuckGoSearchRun, tool
from langchain.agents import create_agent
import requests


search_tool = DuckDuckGoSearchRun()


# ----------- Custom Tools -----------------#
@tool
def get_weather_data(city: str) -> dict:
    """Fetch the current weather data for the given city."""
    url = f"https://api.weatherapi.com/v1/current.json?key=66891608d5884b1db2e52451251110&q={city}&aqi=no"
    response = requests.get(url)
    return response.json()


# -------------- LLM --------------------------#
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    temperature=0.5,
)
model = ChatHuggingFace(llm=llm)


# ----------- Agent -----------------#
agent = create_agent(
    model=model,
    tools=[search_tool, get_weather_data],
    system_prompt="""
You are a helpful AI assistant.

Rules:
- Use DuckDuckGoSearchRun when web information is needed.
- Use get_weather_data when weather information is needed.
- If multiple steps are required, perform them one by one.
- Always use tool outputs before answering.
- Give concise answers.
"""
)


# ----------- Invoke -----------------#
response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "find the capital of madhya pradesh then find its current weather conditions"
            }
        ]
    }
)


# ----------- Output -----------------#
print(response["messages"][-1].content)