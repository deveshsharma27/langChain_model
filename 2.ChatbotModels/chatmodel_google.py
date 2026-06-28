from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

prompt = """
Write exactly 4 lines of poem about rainy season.
Each line should be separate.
"""

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash",
                              temperature=0.5,
                              max_output_tokens=100)
result=model.invoke(prompt)
print(result.content)

# from langchain_google_genai import ChatGoogleGenerativeAI
# from dotenv import load_dotenv

# load_dotenv()

# # os.environ["GOOGLE_API_KEY"] = "AIzaSyBdGDNveUC5bbULxs-v-2SBsUlPtOGzur0"



# model = ChatGoogleGenerativeAI(
#    model="gemini-2.5-flash",
#     temperature=0.7,
#     max_output_tokens=300
# )

# result = model.invoke(prompt)

# print(result.content)