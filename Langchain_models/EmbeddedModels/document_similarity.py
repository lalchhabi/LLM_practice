from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


embedding = HuggingFaceEmbeddings(model = "sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Nepal is the beautiful country in the world where Mt Everest is Situated and Lord Buddha was born here.",
    "Kathmandu is the capital city of Nepal located in Bagmati Province",
    "Chitwan is the developing city of Nepal where Chitwan National Park is located",
    "Pokhara is the beautiful city of Nepal for tourist destination"
]

query = "Tell me about the kathmandu"

doc_embeddings = embedding.embed_documents(documents)

query_embeddings = embedding.embed_query(query)

scores = cosine_similarity([query_embeddings],doc_embeddings)[0]

index, score = (sorted(list(enumerate(scores)), key = lambda x:x[1])[-1])

print(query)
print(documents[index])
print("Similarity score is:",str(score))
