import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util

# Step 1: Load your dataset
df = pd.read_csv("sample_stackoverflow.csv")

# Step 2: Load the sentence transformer model
print("✅ Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Step 3: Embed all existing questions
print("🔁 Embedding existing questions...")
corpus = df["text"].tolist()
corpus_embeddings = model.encode(corpus, convert_to_tensor=True)

# Step 4: Define a function to find similar questions
def find_similar_questions(new_question, top_k=3):
    # Embed the new question
    query_embedding = model.encode(new_question, convert_to_tensor=True)

    # Compute cosine similarity
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=top_k)[0]

    # Display results
    print(f"\n🔍 Top {top_k} similar questions:\n")
    for hit in hits:
        score = hit['score']
        idx = hit['corpus_id']
        text = df.iloc[idx]['text']
        print(f"📌 Score: {score:.4f}")
        print(f"💬 Question: {text}\n")

# Step 5: Test with a new question
if __name__ == "__main__":
    question = input("❓ Enter your question: ")
    find_similar_questions(question)
