from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from pydantic import Field,BaseModel
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation',
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm = llm)

### defined pydantic schema

class Person(BaseModel):
    name:str = Field(description="Name of the person")
    age: int = Field(gt = 18, description='Age of the person'),
    address: str = Field(description="Place where they belong")


parser = PydanticOutputParser(pydantic_object=Person)

template1 = PromptTemplate(
    template="Name of the fictional person from {place} in \n {format_instruction}",
    input_variables=['place'],
    partial_variables={'format_instruction':parser.get_format_instructions()}

)

# prompt1 = template1.invoke('Nepal')

# result1 = model.invoke(prompt1)

# final_result = parser.parse(result1.content)

# print(result1.content)


### Using chain 
chain = template1 | model | parser

result = chain.invoke({'place':'Australian'})

print(result)