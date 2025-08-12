from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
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


### prompt2
template2 = PromptTemplate(
    template= "Summarize the following {text} in 5 lines",
    input = ['text']
)

### Using string output parser
parser = StrOutputParser()
chain = template1 | model | parser | template2 | model | parser
result = chain.invoke({'title':'Big Bang theory'})

print(f"Result: {result}")