from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embedding = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

doc = [
    "virat kohli is an indian crickter known for his aggressive batting and leadership.",
    "Ms Dhoni is a former indian captain famous for his calm demeanor and finishing skills",
    "Sachin Tendulkar, also known as God of cricket, holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries",
    "Jasprit Bumrah is an indian fast bowler known for his unorthodox action and yorkers"
]

query = "tell me about dhoni and kohli"

doc_embeddings = embedding.embed_documents(doc)
query_embedding = embedding.embed_query(query)

score = cosine_similarity([query_embedding], doc_embeddings)[0]

print(sorted(list(enumerate(score)), key = lambda x:x[1]))
