from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("Langchain_Documentloader_RAG/research_paper.pdf")

docs = loader.load()

print(f"Metadata: {docs[1].metadata}")
print(f"Page Content: {docs[0].page_content}")