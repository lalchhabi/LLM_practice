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
    template= " Write a report on {title}",
    input_variables= ['title']

)

prompt2 = PromptTemplate(
    template= "Write a 5 lines summary on following {text}",
    input_variables= ['text']

)


parser = StrOutputParser()


sequential_chain = prompt1 | model | parser | prompt2 | model | parser

print(f"Result: {sequential_chain.invoke({'title':'Engineering in Nepal'})}")

sequential_chain.get_graph().print_ascii()


