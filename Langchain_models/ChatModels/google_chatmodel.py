from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

gemini_model = GoogleGenerativeAI(model = "gemini-1.5-pro")

result = gemini_model.invoke("Name largest Tech Company in the world")

print("Result",result.content)