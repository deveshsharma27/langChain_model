from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from typing import TypedDict ,Annotated
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="-----",
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

# Schema
class Review(TypedDict):
    summary: Annotated[str, 'positive or negative  or neutral']
    sentiment: Annotated[str,' brief summary ']


# Create structured output model
structured_output = model.with_structured_output(Review)

result = structured_output.invoke(
    """
    The hardware is great, but the software feels bloated.
    There are too many pre-installed apps that I can't remove.
    Also, the UI looks outdated compared to other brands.
    Hoping for a software update to fix this.
    """
)

print(result)