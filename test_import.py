import chromadb

client = chromadb.PersistentClient(path="chromadb")

collection = client.get_collection("candidates")

print("Collection name:", collection.name)

print("Number of candidates:")

print(collection.count())