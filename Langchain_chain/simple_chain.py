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

prompt1 = PromptTemplate(
    template = "Write a 5 facts about {topic}",
    input_variables= ['topic']
)

parser = StrOutputParser()

simple_chain = prompt1 | model | parser

result1 = simple_chain.invoke({'topic':'AI'})

print(f"Result: {result1}")


#### Visualize the chain
simple_chain.get_graph().print_ascii()