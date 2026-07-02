from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

print("Loading model...")
model = SentenceTransformer(MODEL_NAME)

print("Reading Job Description...")

with open(
    "data/job_description.txt",
    "r",
    encoding="utf-8"
) as f:

    job_description = f.read()

print("Generating embedding...")

embedding = model.encode(job_description)

print()

print("Embedding created successfully!")

print()

print("Embedding dimension:")

print(len(embedding))