from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

model_id = "HuggingFaceH4/zephyr-7b-beta"

# Load tokenizer and model manually with GPU + float16
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",  # Automatically assigns model to GPU
    torch_dtype=torch.float16  # Efficient for RTX 4090
)

# Define pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    temperature=0.1,
    max_new_tokens=100,
    device=0  # GPU ID 0
)

# Use in LangChain
llm = HuggingFacePipeline(pipeline=pipe)
chat_model = ChatHuggingFace(llm=llm)

# Test it
result = chat_model.invoke("What is the highest mountain in the world?")
print(result.content)
