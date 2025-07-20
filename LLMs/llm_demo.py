from langchain_openai import OpenAI
from dotenv import load_dotenv


load_dotenv()

llm_open = OpenAI(model = "gpt-3.5-turbo-instruct")
result = llm_open.invoke("What is the biggest country in the world")
print("Result",result)