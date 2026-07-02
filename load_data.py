import json
from pathlib import Path


# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
FILE_PATH = BASE_DIR / "data" / "candidates.jsonl"


def load_first_candidate():

    with open(FILE_PATH, "r", encoding="utf-8") as file:

        first_line = file.readline()

        candidate = json.loads(first_line)

        return candidate


if __name__ == "__main__":

    candidate = load_first_candidate()

    print("Dataset location:")
    print(FILE_PATH)

    print("\nCandidate keys:")
    print(candidate.keys())

    print("\nCandidate ID:")
    print(candidate["candidate_id"])