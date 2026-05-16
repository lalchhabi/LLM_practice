### Import libraries
from langchain.tools import tool
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import requests, os, json
from langchain_core.tools import InjectedToolArg
from typing import Annotated


### Load environment variables
load_dotenv()

### Add the tools for execution
@tool 
def currency_conversion_rate(base_currency: str, target_currency: str) -> float:
    """This function fetch the currency conversion rate using base currency and target currency
    Args:
        base_currency (str): Currency that should be convert
        target_currency (float): Currency that should get converted result

    Returns:
        float: Conversion Rate
    """
    url = f"https://v6.exchangerate-api.com/v6/9903a11cbc0b915811ac974f/pair/{base_currency}/{target_currency}"

    response = requests.get(url)

    return response.json()

@tool
def calculate_currency(base_currency: int, conversion_rate: Annotated[float, InjectedToolArg])->float: ### here injected tool arg disable LLM value to guess converted rate instead it allows developer to place the value
    """Multiplies the base currency with the conversion rate to get the result
    Args:
        base_currency (int): Given currency 
        conversion_rate (float): Conversion Rate of currency
    """
    result = base_currency * conversion_rate
    return result


### Load Groq model
groq_model = ChatGroq(
    model="qwen/qwen3-32b",
    api_key=os.getenv("GROQ_API_KEY")
)

### message list to collect all kind of message
messages = []

#### Binds the tool in llm
llm_with_tools = groq_model.bind_tools([currency_conversion_rate, calculate_currency])

query = "Can you calculate the conversion rate between NPR and USD and based on the conversion rate can you convert the 10 NPR into USD"

human_message = HumanMessage(query)
messages.append(human_message)

### Implement tool calling here
ai_message = llm_with_tools.invoke(query)
messages.append(ai_message)

### Execute toolcall 
for tool_call in ai_message.tool_calls:
    ### Execute the first tool and get the value of conversion rate
    if tool_call['name'] == 'currency_conversion_rate':
        tool_message1 = currency_conversion_rate.invoke(tool_call)

        ### fetch the conversion rate
        conversion_rate = json.loads(tool_message1.content)['conversion_rate']

        ### append this tool_message1 into message list
        messages.append(tool_message1)

    ### Execute the second tool using conversion rate from tool 1
    if tool_call['name'] == 'calculate_currency':
        # fetch the current arg
        tool_call['args']['conversion_rate'] = conversion_rate
        tool_message2 = calculate_currency.invoke(tool_call)
        messages.append(tool_message2)


### Integrate this entire message or context in LLM model
print(llm_with_tools.invoke(messages).content)