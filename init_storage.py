import json

# Empty list to store questions and embeddings
data = []

# Save it to a file
with open("questions.json", "w") as f:
    json.dump(data, f)

print("✅ Initialized questions.json (empty)")
