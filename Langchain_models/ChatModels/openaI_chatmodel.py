from langchain_openai import ChatOpenAI
from dotenv import load_dotenv


load_dotenv()

openAI_model = ChatOpenAI(model = "gpt-4o", temperature=0.3)
result = openAI_model.invoke("Name the highest mountain")
print("Result",result.content)