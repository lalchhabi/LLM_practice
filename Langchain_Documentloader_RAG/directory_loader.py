from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader

loader = DirectoryLoader(
    path = "Langchain_Documentloader_RAG/pdf_files",
    glob="*.pdf",
    loader_cls= PyPDFLoader
)


# docs = loader.load()

docs = loader.lazy_load()

### If we have less files we will use load function because it will load the pdf files once in a memory and if we have more pdf files.
### we will use lazy load function because it load pdf file one by one in a memory.

#### Load the document details
# print(docs[1].metadata)
# print(docs[0].page_content)

for document in docs:
    print(document.metadata)