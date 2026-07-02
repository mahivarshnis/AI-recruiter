import pandas as pd


df = pd.read_parquet(
    "outputs/candidate_text.parquet"
)


print("Number of candidates:")
print(len(df))


print("\nColumns:")
print(df.columns)


print("\nFirst Candidate Text:")
print(df["candidate_text"].iloc[0])