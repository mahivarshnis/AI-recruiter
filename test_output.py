import pandas as pd


# =====================================
# FILE PATHS
# =====================================

INPUT_FILE = "outputs/ranked_candidates.csv"

OUTPUT_FILE = "team_codenexus.csv"


# =====================================
# LOAD RANKED RESULTS
# =====================================

print("Loading ranked candidates...")

df = pd.read_csv(INPUT_FILE)



# =====================================
# VALIDATION
# =====================================

required_columns = [
    "candidate_id",
    "final_score",
    "explanation"
]


for col in required_columns:

    if col not in df.columns:

        raise Exception(
            f"Missing column: {col}"
        )



# =====================================
# TAKE TOP 100 ONLY
# =====================================

df = df.head(100)



# =====================================
# CREATE SUBMISSION FORMAT
# =====================================

submission = pd.DataFrame()


submission["candidate_id"] = (
    df["candidate_id"]
)



submission["rank"] = range(
    1,
    len(df)+1
)



submission["score"] = (
    df["final_score"]
)



submission["reasoning"] = (
    df["explanation"]
)



# =====================================
# SORT BY RANK
# =====================================

submission = submission.sort_values(
    "rank"
)



# =====================================
# FINAL VALIDATIONS
# =====================================


# Exactly 100 rows

assert len(submission) == 100, (
    f"Expected 100 rows, got {len(submission)}"
)



# Rank check

assert list(submission["rank"]) == list(range(1,101)), (
    "Rank values incorrect"
)



# Duplicate candidate check

assert submission["candidate_id"].is_unique, (
    "Duplicate candidate IDs found"
)



# Score monotonic decreasing

assert all(
    submission["score"].iloc[i] >=
    submission["score"].iloc[i+1]
    for i in range(len(submission)-1)
), (
    "Scores are not non-increasing"
)



# =====================================
# SAVE
# =====================================


submission.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


print("\nSubmission created successfully!")

print(
    "File:",
    OUTPUT_FILE
)


print("\nPreview:")

print(
    submission.head()
)