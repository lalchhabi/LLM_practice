from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation',
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm = llm)

#### prompt1

template1 = PromptTemplate(
    template="Write a detailed report on {title}",
    input_variables=['title']
)


prompt1 = template1.invoke('Big bang theory')

result1 = model.invoke(prompt1)
print(f"First Result is {result1}")

### prompt2
template2 = PromptTemplate(
    template= "Summarize the following {text} in 5 lines",
    input = ['text']
)

prompt2 = template2.invoke(result1.content)

result2 = model.invoke(prompt2)

print(f"Second Result is {result2}")



