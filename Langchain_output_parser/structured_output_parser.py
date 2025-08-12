from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation',
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm = llm)


##### Define schemas
schemas = [
    ResponseSchema(name = "fact_1",description="Fact 1 about the topic"),
    ResponseSchema(name = "fact_2",description="Fact 2 about the topic"),
    ResponseSchema(name = "fact_3",description="Fact 3 about the topic")
]

#### define schema
parser = StructuredOutputParser.from_response_schemas(schemas)

template1 = PromptTemplate(
    template="Write a 3 fact about the {topic} in \n {format_instruction}",
    input_variables= ['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

prompt1 = template1.invoke('Nepal')

result1 = model.invoke(prompt1)

final_result = parser.parse(result1.content) #### Returns valid json file
print(final_result)


# ## Using chain method
# chain = template1 | model | parser

# result = chain.invoke ("Nepal")
# print(result)