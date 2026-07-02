import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler
# -------------------------
# Load embedding model
# -------------------------
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# -------------------------
# Read Job Description
# -------------------------
with open(
    "data/job_description.txt",
    "r",
    encoding="utf-8"
) as f:
    job_description = f.read()

print("Generating JD embedding...")
jd_embedding = model.encode(job_description).tolist()

# -------------------------
# Connect to ChromaDB
# -------------------------
client = chromadb.PersistentClient(path="chromadb")

collection = client.get_collection("candidates")

# -------------------------
# Semantic Search
# -------------------------
print("Searching candidates...")

results = collection.query(
    query_embeddings=[jd_embedding],
    n_results=200
)
print(results.keys())

print("\nFirst distance:")
print(results["distances"][0][0])

# -------------------------
# Create DataFrame
# -------------------------
matches = pd.DataFrame({
    "candidate_id": results["ids"][0],
    "candidate_text": results["documents"][0],
    "distance": results["distances"][0]
})

# Convert distance → similarity


scaler = MinMaxScaler()

matches["semantic_score"] = scaler.fit_transform(
    (-matches["distance"]).values.reshape(-1,1)
)

# Save
matches.to_csv(
    "outputs/semantic_matches.csv",
    index=False
)

print("\nTop 10 Results:\n")
print(matches[["candidate_id", "semantic_score"]].head(10))

print("\nSaved to outputs/semantic_matches.csv")