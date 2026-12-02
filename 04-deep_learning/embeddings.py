from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

text = "I love programming"

embedding = model.encode(text)

print(embedding)