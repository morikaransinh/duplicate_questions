import json
from sentence_transformers import SentenceTransformer, util
import torch

SIMILARITY_THRESHOLD = 0.7  # Only show questions above this similarity

# Load questions
with open("questions.json", "r") as f:
    data = json.load(f)

if not data:
    print("⚠️ No questions found. Add some with add_question.py")
    exit()

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Embed stored questions
stored_texts = [q["text"] for q in data]
stored_embeddings = torch.tensor([q["embedding"] for q in data])

# Get new question
new_question = input("❓ Enter a question to check for duplicates: ").strip()

# Check for exact match
if new_question.lower() in [q.lower() for q in stored_texts]:
    print("⚠️ This exact question has already been asked.")
    exit()

# Embed new question
new_embedding = model.encode(new_question, convert_to_tensor=True)

# Calculate similarity
hits = util.semantic_search(new_embedding, stored_embeddings, top_k=5)[0]

# Filter by threshold
filtered_hits = [hit for hit in hits if hit['score'] >= SIMILARITY_THRESHOLD]

# Show results
if filtered_hits:
    print(f"\n🔍 Found {len(filtered_hits)} similar question(s) (score > {SIMILARITY_THRESHOLD}):\n")
    for hit in filtered_hits:
        idx = hit["corpus_id"]
        print(f"📌 Score: {hit['score']:.4f}")
        print(f"💬 {stored_texts[idx]}")
        print("-" * 60)
else:
    print("✅ No strong duplicates found — looks like a new question!")
