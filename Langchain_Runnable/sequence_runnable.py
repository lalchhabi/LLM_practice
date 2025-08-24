from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv
import os


load_dotenv()

#### define model from huggingface
llm = HuggingFaceEndpoint(
    repo_id= "google/gemma-2-2b-it",
    task = "text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")

)

model =  ChatHuggingFace(llm = llm)

prompt1 = PromptTemplate(
    template="Write a interesting fact of {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template="Explain the following {fact}",
    input_variables=['fact']
)

parser = StrOutputParser()


runnable_sequence = RunnableSequence(prompt1, model, parser, prompt2, model, parser)

result = runnable_sequence.invoke({'topic':"GenAI"})
print(f"Result: {result}")