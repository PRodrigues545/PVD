import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
model = os.getenv("GEMINI_MODEL")

if not api_key or not model:
    raise SystemExit("Faltam GOOGLE_API_KEY ou GEMINI_MODEL no ficheiro .env")

llm = ChatGoogleGenerativeAI(model=model, temperature=0, timeout=60, max_retries=5)
chain = llm | StrOutputParser()

print(chain.invoke("Diz olá numa frase curta."))