from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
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
    template= (
    "Classify the sentiment of the following feedback as either Positive or Negative.\n"
        "Feedback: {feedback}\n\n"
        "Respond ONLY in valid JSON using this format:\n{format_instruction}"
        "Do NOT describe the schema. Only return valid JSON with actual values."),
    input_variables= ['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
    # template=(
    #     "Classify the sentiment of the following feedback as either Positive or Negative.\n"
    #     "Feedback: {feedback}\n\n"
    #     "Respond ONLY in valid JSON using this exact format:\n"
    #     '{"sentiment": "Positive"}'
    # ),
    # input_variables= ['feedback'],
)

Prompt2 = PromptTemplate(
    template=("Give a approapriate positive response on this feedback {feeback}"),
    input_variables=['feedback']
)

Prompt3 = PromptTemplate(
    template=("Give a approapriate negative response on this feedback {feedback}"),
    input_variables= ['feedback']

)

classifier_chain = Prompt1 | model | parser2

# result = classifier_chain.invoke({'feedback':"This phone is Disgusting"})
# print(f"Result: {type(result)}")
# print(f'Result: {result.sentiment}')

conditional_chain = RunnableBranch(
    (lambda x:x.sentiment == 'Positive', Prompt2 | model | parser2),
    (lambda x:x.sentiment =='Negative', Prompt3 | model | parser2),
    RunnableLambda(lambda x: "could not find sentiment")
)

final_chain = classifier_chain | conditional_chain

print(final_chain.invoke({'feedback': "This is disgusting movie. I don't like this movie"}))

final_chain.get_graph().print_ascii()