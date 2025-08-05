import json
from sentence_transformers import SentenceTransformer
import os

# Load or create storage
if os.path.exists("questions.json"):
    with open("questions.json", "r") as f:
        data = json.load(f)
else:
    data = []

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Ask for new question
new_question = input("❓ Enter your new question: ").strip()

# Check if already asked verbatim
if any(q["text"].strip().lower() == new_question.lower() for q in data):
    print("⚠️ This exact question was already asked!")
    exit()

# Embed question
embedding = model.encode(new_question).tolist()

# Add to list
data.append({
    "text": new_question,
    "embedding": embedding
})

# Save back to file
with open("questions.json", "w") as f:
    json.dump(data, f)

print("✅ Question added successfully.")
