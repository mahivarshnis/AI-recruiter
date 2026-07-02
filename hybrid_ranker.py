import pandas as pd


# =====================================
# FILE PATHS
# =====================================

SEMANTIC_FILE = "outputs/semantic_matches.csv"

CANDIDATE_FILE = "outputs/filtered_candidate_text.parquet"

OUTPUT_FILE = "outputs/ranked_candidates.csv"



# =====================================
# LOAD DATA
# =====================================

print("Loading semantic matches...")

semantic = pd.read_csv(
    SEMANTIC_FILE
)


print("Loading candidate data...")

candidates = pd.read_parquet(
    CANDIDATE_FILE
)


print("Merging data...")


df = semantic.merge(
    candidates,
    on="candidate_id",
    how="left"
)



# =====================================
# SCORING FUNCTIONS
# =====================================


def experience_score(years):

    if pd.isna(years):
        return 0


    # JD requirement: 5-9 years

    if 5 <= years <= 9:

        return 1.0


    elif years < 5:

        return years / 5


    else:

        return max(
            0.5,
            1 - ((years - 9) / 15)
        )



def notice_score(days):

    if pd.isna(days):
        return 0.5


    if days <= 30:

        return 1


    elif days <= 60:

        return 0.8


    elif days <= 90:

        return 0.5


    else:

        return 0.2



def open_score(value):

    if value:

        return 1

    return 0.3




# =====================================
# COMPANY TYPE SCORE
# =====================================


service_companies = [

    "tcs",
    "infosys",
    "wipro",
    "cognizant",
    "capgemini",
    "accenture",
    "hcl",
    "tech mahindra"

]


def company_score(text):

    text = str(text).lower()


    for company in service_companies:

        if company in text:

            return 0.5


    return 1




# =====================================
# NORMALIZE FEATURES
# =====================================


df["experience_score"] = (
    df["experience"]
    .apply(experience_score)
)



df["notice_score"] = (
    df["notice_period"]
    .apply(notice_score)
)



df["open_score"] = (
    df["open_to_work"]
    .apply(open_score)
)



df["company_score"] = (
    df["career_text"]
    .apply(company_score)
)



df["github_norm"] = (

    df["github_score"]
    /
    10

)



df["response_norm"] = (

    df["response_rate"]

)



# =====================================
# SKILL MATCHING
# =====================================


required_skills = [

    "python",
    "machine learning",
    "ml",
    "nlp",
    "llm",
    "embeddings",
    "retrieval",
    "ranking",
    "vector database",
    "vector databases",
    "milvus",
    "pinecone",
    "faiss",
    "weaviate",
    "qdrant",
    "rag",
    "transformers",
    "bert",
    "pytorch",
    "tensorflow",
    "spark",
    "airflow",
    "sql",
    "lora",
    "qlora",
    "peft",
    "fine tuning",
    "fine-tuning"

]



def find_matching_skills(skills):

    if pd.isna(skills):

        return ""


    skills = skills.lower()


    matched = []


    for skill in required_skills:


        if skill in skills:

            matched.append(
                skill.title()
            )


    return ", ".join(
        sorted(set(matched))
    )




df["matched_skills"] = (

    df["skills"]
    .apply(find_matching_skills)

)



df["skill_count"] = (

    df["matched_skills"]
    .apply(
        lambda x:
        len(x.split(","))
        if x else 0
    )

)




# =====================================
# FINAL HYBRID SCORE
# =====================================


df["final_score"] = (

    0.50 * df["semantic_score"]

    +

    0.15 * df["experience_score"]

    +

    0.10 * df["github_norm"]

    +

    0.10 * df["response_norm"]

    +

    0.05 * df["company_score"]

    +

    0.05 * df["notice_score"]

    +

    0.05 * df["open_score"]

)




# =====================================
# EXPLANATION GENERATOR
# =====================================


def generate_explanation(row):

    reasons = []


    # -----------------------------
    # Semantic JD Match
    # -----------------------------

    if row["semantic_score"] >= 0.90:

        reasons.append(
            f"very strong match with job requirements (semantic score {row['semantic_score']:.2f})"
        )

    elif row["semantic_score"] >= 0.75:

        reasons.append(
            "strong alignment with the AI Engineer job description"
        )

    else:

        reasons.append(
            "moderate alignment with the job requirements"
        )



    # -----------------------------
    # Experience Fit
    # -----------------------------

    if 5 <= row["experience"] <= 9:

        reasons.append(
            f"{row['experience']} years experience matches the required seniority range"
        )

    elif row["experience"] > 9:

        reasons.append(
            f"{row['experience']} years of industry experience"
        )

    else:

        reasons.append(
            "less experience than preferred range"
        )



    # -----------------------------
    # Skills Match
    # -----------------------------

    if row["skill_count"] >= 5:

        reasons.append(
            f"strong AI skill coverage: {row['matched_skills']}"
        )

    elif row["skill_count"] > 0:

        reasons.append(
            f"relevant skills found: {row['matched_skills']}"
        )



    # -----------------------------
    # AI System Experience
    # -----------------------------

    ai_system_skills = [

        "Embeddings",
        "Retrieval",
        "Vector",
        "Milvus",
        "Pinecone",
        "FAISS",
        "RAG",
        "LLM",
        "Fine-Tuning",
        "Transformers"

    ]


    ai_matches = []


    candidate_skills = str(
        row["matched_skills"]
    ).lower()


    for skill in ai_system_skills:

        if skill.lower() in candidate_skills:

            ai_matches.append(skill)



    if len(ai_matches) >= 2:

        reasons.append(
            "hands-on exposure to modern AI systems: "
            + ", ".join(ai_matches)
        )



    # -----------------------------
    # Product Engineering Signal
    # -----------------------------

    if row["company_score"] == 1:

        reasons.append(
            "experience appears aligned with product engineering environments"
        )



    # -----------------------------
    # GitHub Activity
    # -----------------------------

    if row["github_score"] >= 8:

        reasons.append(
            "strong engineering activity signal from GitHub"
        )



    elif row["github_score"] < 3:

        reasons.append(
            "limited public engineering activity signal"
        )



    # -----------------------------
    # Recruiter Engagement
    # -----------------------------

    if row["response_rate"] >= 0.5:

        reasons.append(
            "high recruiter response likelihood"
        )


    elif row["response_rate"] < 0.2:

        reasons.append(
            "low recruiter engagement signal"
        )



    # -----------------------------
    # Availability
    # -----------------------------

    if row["open_to_work"]:

        reasons.append(
            "currently open to opportunities"
        )



    # -----------------------------
    # Notice Period
    # -----------------------------

    if row["notice_period"] <= 30:

        reasons.append(
            "short notice period improves hiring feasibility"
        )

    elif row["notice_period"] > 90:

        reasons.append(
            "long notice period may delay joining"
        )



    # -----------------------------
    # Location
    # -----------------------------

    location = str(
        row["location"]
    )


    if location.lower() in [

        "pune",
        "noida",
        "hyderabad",
        "mumbai",
        "delhi"

    ]:

        reasons.append(
            f"location aligns with preferred hiring regions ({location})"
        )



    # -----------------------------
    # Final Explanation
    # -----------------------------

    return (

        "Ranked based on "

        +

        ", ".join(reasons)

        +

        "."

    )


df["explanation"] = (

    df.apply(
        generate_explanation,
        axis=1
    )

)




# =====================================
# SORT + RANK
# =====================================


df = df.sort_values(

    by="final_score",

    ascending=False

)



df["rank"] = range(

    1,

    len(df)+1

)




# =====================================
# SAVE TOP 100
# =====================================


output_columns = [

    "rank",

    "candidate_id",

    "name",

    "title",

    "experience",

    "semantic_score",

    "final_score",

    "matched_skills",

    "github_score",

    "response_rate",

    "notice_period",

    "open_to_work",

    "explanation"

]



df.head(100)[output_columns].to_csv(

    OUTPUT_FILE,

    index=False

)



print("\n==============================")

print("TOP 100 CANDIDATES GENERATED")

print("==============================\n")



print(

    df.head(10)[

        [

            "rank",

            "candidate_id",

            "name",

            "title",

            "final_score"

        ]

    ]

)



print(

    "\nSaved:",

    OUTPUT_FILE

)