import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd


df = pd.read_parquet("outputs/filtered_candidate_text.parquet")


model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


client = chromadb.PersistentClient(
    path="chromadb"
)


collection = client.get_or_create_collection(
    name="candidates"
)


for index, row in df.iterrows():

    embedding = model.encode(
        row["candidate_text"]
    ).tolist()


    collection.add(

        ids=[
            row["candidate_id"]
        ],

        documents=[
            row["candidate_text"]
        ],

        embeddings=[
            embedding
        ]

    )


    if index % 1000 == 0:
        print(index)


print("Embedding completed")