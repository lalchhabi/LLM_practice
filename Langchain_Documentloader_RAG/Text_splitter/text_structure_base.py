from langchain.text_splitter import RecursiveCharacterTextSplitter

sample__text = "Agentic AI refers to AI systems designed to act more like agents rather than passive tools. These systems can make decisions, plan actions, and execute tasks autonomously within a defined scope. Unlike traditional AI that only responds to prompts, agentic AI can proactively explore options to achieve goals. It often combines reasoning, memory, and planning to adapt in dynamic situations. In Retrieval-Augmented Generation (RAG) and similar setups, agentic AI can decide what information to fetch and how to use it. It can chain multiple steps together, like searching, analyzing, and summarizing, without constant human instructions. This makes it closer to human-like problem solving, where initiative and adaptability matter. At the same time, agentic AI is bounded by rules, safety checks, and constraints to avoid uncontrolled behavior. Its applications include research assistants, workflow automation, and complex decision support. Overall, agentic AI moves beyond simple answers toward systems that can act, adapt, and collaborate intelligently."

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 0
)

result = splitter.split_text(sample__text)

print(len(result))
print(result)