from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model = "sentence-transformers/all-MiniLM-L6-v2")

#### For word or a single query
# text = "My name is Chhabi Lal Tamang"
# result = embedding.embed_query(text)
# print(str(result))

### For documents
docs = [
    "Hi, it's me Chhabi",
    "I am a Machine Learning Engineer",
    "I love playing football"
]

result = embedding.embed_documents(docs)

print(str(result))
