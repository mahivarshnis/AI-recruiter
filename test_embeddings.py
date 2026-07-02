import numpy as np


embeddings = np.load(
    "outputs/candidate_embeddings.npy"
)


print(embeddings.shape)

print(
    embeddings[0][:10]
)