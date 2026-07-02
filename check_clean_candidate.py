import pandas as pd


df = pd.read_parquet(
    "outputs/clean_candidates.parquet"
)


print("Number of candidates:")
print(len(df))


print("\nColumns:")
print(df.columns)


print("\nFirst candidate:")
print(df.iloc[0])