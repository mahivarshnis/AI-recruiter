import chromadb

client = chromadb.PersistentClient(path="chromadb")
collection = client.get_collection("candidates")

result = collection.get(limit=1)

print("ID:")
print(result["ids"][0])

print("\nStored Document:")
print(result["documents"][0][:500])

print("\nEmbedding length:")
print(len(result["embeddings"][0]))