
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage, SystemMessage

# Load environment variables from .env
load_dotenv()

system_message = "You are a helpful assistant that answers questions. You give concise and informative responses.   "

messages = [
    SystemMessage(content=system_message),
    HumanMessage(content="Who is Modi")
]

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set in the environment.")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    api_key=API_KEY
)

response = llm.invoke(messages)

print(response.content)