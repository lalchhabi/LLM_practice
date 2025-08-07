from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model = "text-embedding-3-large", dimensions=32)

documents = [
    "Hi my name is Chhabi lal Tamang",
    "I live in Nepal",
    "I am ML Engineer"
]

result = embedding.embed_documents(documents)
print(str(result))