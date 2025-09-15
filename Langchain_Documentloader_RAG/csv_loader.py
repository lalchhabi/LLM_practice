from langchain_community.document_loaders import CSVLoader

csv_path = 'Langchain_Documentloader_RAG/sample.csv'
loader = CSVLoader(csv_path)

docs = loader.load()

print(docs[5])