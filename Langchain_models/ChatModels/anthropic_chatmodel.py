from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

claude_model = ChatAnthropic(model = "Claude 3.5 Opus")

result = claude_model.invoke("Name the largest AI company in the world??")

print("Result",result.content)