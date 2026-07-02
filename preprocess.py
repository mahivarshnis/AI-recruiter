import json
import pandas as pd
from tqdm import tqdm


INPUT_FILE = "data/candidates.jsonl"

OUTPUT_FILE = "outputs/clean_candidates.parquet"



def extract_candidate(data):

    profile = data.get("profile", {})

    signals = data.get(
        "redrob_signals",
        {}
    )


    # Skills extraction
    skills = ", ".join(
        [
            skill.get("name","")
            for skill in data.get("skills", [])
        ]
    )


    # Career history extraction
    career_text = " ".join(

        [
            history.get("description","")
            for history in data.get("career_history", [])
        ]

    )


    # Education
    education = " ".join(

        [
            edu.get("degree","") +
            " " +
            edu.get("field_of_study","")

            for edu in data.get("education", [])

        ]

    )


    return {


        "candidate_id":
            data.get("candidate_id"),


        "name":
            profile.get("anonymized_name"),


        "title":
            profile.get("current_title"),


        "summary":
            profile.get("summary"),


        "experience":
            profile.get("years_of_experience",0),


        "skills":
            skills,


        "career_text":
            career_text,


        "education":
            education,


        "location":
            profile.get("location"),



        # =====================
        # REDROB SIGNALS
        # =====================


        "open_to_work":
            signals.get(
                "open_to_work_flag",
                False
            ),


        "notice_period":
            signals.get(
                "notice_period_days",
                999
            ),


        "response_rate":
            signals.get(
                "recruiter_response_rate",
                0
            ),


        "applications_30d":
            signals.get(
                "applications_submitted_30d",
                0
            ),


        "last_active_date":
            signals.get(
                "last_active_date"
            ),


        "profile_score":
            signals.get(
                "profile_completeness_score",
                0
            ),


        "github_score":
            signals.get(
                "github_activity_score",
                0
            ),


        "interview_completion_rate":
            signals.get(
                "interview_completion_rate",
                0
            ),


        "offer_acceptance_rate":
            signals.get(
                "offer_acceptance_rate",
                0
            ),


        "saved_by_recruiters":
            signals.get(
                "saved_by_recruiters_30d",
                0
            )

    }



def main():

    candidates = []


    print("Reading JSONL...")


    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:


        for line in tqdm(file):

            data = json.loads(line)

            candidates.append(
                extract_candidate(data)
            )



    df = pd.DataFrame(
        candidates
    )


    print(
        "Total candidates:",
        len(df)
    )


    df.to_parquet(
        OUTPUT_FILE,
        index=False
    )


    print(
        "Saved:",
        OUTPUT_FILE
    )



if __name__ == "__main__":
    main()