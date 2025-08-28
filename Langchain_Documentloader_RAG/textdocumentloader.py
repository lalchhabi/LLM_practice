from langchain_community.document_loaders import TextLoader

loader = TextLoader("Langchain_Documentloader_RAG/RAG.txt")

docs = loader.load()

print(type(docs))
print(len(docs))
# print(docs[0])
print("Page Content",docs[0].page_content)
print("Metadata",docs[0].metadata)
