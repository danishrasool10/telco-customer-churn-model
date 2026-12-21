# test_groq.py
import os
import ssl
import httpx
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# Bypass SSL verification -- development only on corporate network
http_client = httpx.Client(verify=False)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.1,
    max_tokens=100,
    http_client=http_client,
)

response = llm.invoke("Say hello in one sentence.")
print(response.content)