from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from pydantic import BaseModel, Field
from typing import TypedDict, Literal
from dotenv import load_dotenv
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

### Schema
#### Pydantic schema
class product_review(BaseModel):
    summary: str = Field(description="Summary of the product",default=None)
    sentiment: Literal['pos','neg'] = Field(description="Sentiment of the product")

structured_result = model.with_structured_output(product_review)

prompt_text = "Provide a summary and sentiment (positive, negative, or neutral) for the following review:\n\n This laptop is fast and most reliable with strong Nvidia Graphics of 4090 with 16GB RAM. We can process it in multiple cores so that it is most reliable in Video Editing and strong AI model training."

result = structured_result.invoke("Summarize the following text:\n\n" + prompt_text)

print(f"Result",result)

