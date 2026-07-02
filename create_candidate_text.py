import pandas as pd

INPUT_FILE = "outputs/filtered_candidates.parquet"
OUTPUT_FILE = "outputs/filtered_candidate_text.parquet"


def build_candidate_text(row):

    text = f"""
Candidate Profile

Current Role:
{row['title']}

Experience:
{row['experience']} years

Professional Summary:
{row['summary']}

Skills:
{row['skills']}

Career History:
{row['career_text']}

Education:
{row['education']}

Location:
{row['location']}

Availability:
Open to Work = {row['open_to_work']}

Notice Period:
{row['notice_period']} days

GitHub Activity Score:
{row['github_score']}

Recruiter Response Rate:
{row['response_rate']}

Profile Completeness:
{row['profile_score']}

Interview Completion Rate:
{row['interview_completion_rate']}

Offer Acceptance Rate:
{row['offer_acceptance_rate']}

Saved by Recruiters:
{row['saved_by_recruiters']}
"""

    return " ".join(text.split())


def main():

    print("Loading filtered candidates...")

    df = pd.read_parquet(INPUT_FILE)

    print("Candidates:", len(df))

    df["candidate_text"] = df.apply(
        build_candidate_text,
        axis=1
    )

    df.to_parquet(
        OUTPUT_FILE,
        index=False
    )

    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()