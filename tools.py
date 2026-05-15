### Import regular libraries
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

### Load environment variables
load_dotenv()


### Define Huggingface models
llm = HuggingFaceEndpoint(
    repo_id = 'meta-llama/Meta-Llama-3-8B-Instruct',
    task = "conversational",
    huggingfacehub_api_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm = llm)
api_key=os.getenv("GROQ_API_KEY")
print("API key",api_key)

### Load Groq model
groq_model = ChatGroq(
    model="lama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

### Create a custom tools here

@tool
def multiply(a:int, b:int) ->int:
    """Give two numbers this function return multiple of two numbers
    """
    return a * b


llm_with_tool = groq_model.bind_tools([multiply])  ### bind llm with custom tools

### Call the llm to generate response
result = llm_with_tool.invoke("Hello")
print(result.content)

# print(llm_with_tool)
# print(multiply.name)
# print(multiply.description)
# print(multiply.args)
