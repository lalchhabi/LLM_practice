from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

# Use HuggingFaceEndpoint directly
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation",   # try "text2text-generation" if needed
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model = ChatHuggingFace(llm = llm)

loader = TextLoader("Langchain_Documentloader_RAG/RAG.txt")

prompt = PromptTemplate(
    template="Write a summary about follwing:\n{text}",
    input_variables=['text']
)

parser = StrOutputParser()

chain = prompt | model | parser

docs = loader.load()

result = chain.invoke({'text': docs[0].page_content})

print("Page Content:", docs[0].page_content)
print("\nSummary:\n", result)
