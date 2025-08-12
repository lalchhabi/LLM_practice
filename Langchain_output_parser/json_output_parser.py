from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation',
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm = llm)

parser = JsonOutputParser()
template1 = PromptTemplate(
    template="Write a name height and country name of {object} in \n {format_instruction}",
    input_variables= ['object'],
    partial_variables = {'format_instruction' : parser.get_format_instructions()}
)

# prompt1 = template1.invoke('Richest person')
# result = model.invoke(prompt1)

### Using chain
chain = template1 | model | parser

result = chain.invoke({"object": "Highest Mountain"})

print(result)
