from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model = 'text-embedding-3-large', dimensions=32)

doc = [
    "Delhi is the Capital of India",
    "Kolkata is the Capital of west Bengal",
    "Delhi is the union teritory"
]

result = embedding.embed_documents(doc)

print(str(result))

