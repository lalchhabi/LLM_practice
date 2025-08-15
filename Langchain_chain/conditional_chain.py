from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
import os

load_dotenv()

llm1 = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation',
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)



model = ChatHuggingFace(llm = llm1)
parser = StrOutputParser()


### define pydantic schema here
class Sentiment(BaseModel):
    sentiment: Literal['Positive','Negative'] = Field(description="It is the sentiment of feebback which should be either positive or negative")

parser2 = PydanticOutputParser(pydantic_object=Sentiment)


Prompt1 = PromptTemplate(
    template= "Classify the sentiment of the following feedback as either Positive or Negative.\n"
        "Feedback: {feedback}\n\n"
        "Respond ONLY in valid JSON using this format:\n{format_instruction}",
    input_variables= ['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)

chain = Prompt1 | model | parser2

result = chain.invoke({'feedback':"This phone is Amazing"})
print(result)