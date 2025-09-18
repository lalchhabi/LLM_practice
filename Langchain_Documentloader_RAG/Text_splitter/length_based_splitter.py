from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("Langchain_Documentloader_RAG/pdf_files/research_paper.pdf")

docs = loader.load()



splitter = CharacterTextSplitter(
    chunk_size = 120,
    chunk_overlap = 0,
    separator= ''
)

### Split the raw text
# text = "Retrieval-Augmented Generation (RAG) is an AI approach that combines **information retrieval** with **language generation** to produce accurate and context-aware responses. Instead of relying solely on an LLM’s internal knowledge, RAG retrieves relevant documents from an external database (e.g., vector store) and passes them to the model as context. The pipeline typically includes **document loading**, **chunking**, **embedding**, **vector search**, and **LLM query answering**. This method improves factual accuracy, handles up-to-date information, and reduces hallucinations. RAG is widely used for **chatbots, document search, and knowledge assistants**."

# result = splitter.split_text(text)
# print(result)

result1 = splitter.split_documents(docs)
print(result1[0].page_content)
print(result1[1].page_content)

