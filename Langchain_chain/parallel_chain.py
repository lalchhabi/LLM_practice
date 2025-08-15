from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
import os

load_dotenv()

llm1 = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation',
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

llm2 = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task = "text-generation",
    huggingfacehub_api_token= os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model1 = ChatHuggingFace(llm = llm1)
model2 = ChatHuggingFace(llm = llm2)

prompt1 = PromptTemplate(
    template="Write a short and simple notes about the following {text}",
    input_variables=['text'],
)

prompt2 = PromptTemplate(
    template='Generate a 5 questions answers on this following {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template= "Merge the provided short notes on following {notes} and  question answers {quiz} in a single document",
    input_variables= ['notes', 'quiz']
)

parser = StrOutputParser()

#### Generate chain of parallel
parallel_chain = RunnableParallel({
    "notes": prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

input_text = "A Large Language Model (LLM) is an advanced type of artificial intelligence designed to understand and generate human language. Built mainly on transformer architectures, LLMs are trained on massive amounts of text data, enabling them to perform a wide range of tasks such as answering questions, writing content, summarizing information, translating languages, generating code, and holding conversations—all without needing task-specific training. They work by predicting words or tokens in sequence, using billions or even trillions of parameters to capture the structure and meaning of language. Modern LLMs are often improved through fine-tuning techniques like instruction tuning or reinforcement learning with human feedback to make them follow user prompts more accurately. While these models are powerful and versatile, they also face challenges such as producing incorrect information (hallucinations), reflecting biases from their training data, consuming significant computing resources, and raising concerns about ethics and data privacy. Recent developments include multimodal LLMs that can process not only text but also images, audio, or video, as well as more efficient open-source models that make this technology accessible to a wider audience."

result = chain.invoke({"text":input_text})

print(f"Result: {result}")

chain.get_graph().print_ascii()