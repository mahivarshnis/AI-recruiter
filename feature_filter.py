import pandas as pd


INPUT_FILE = "outputs/clean_candidates.parquet"

OUTPUT_FILE = "outputs/filtered_candidates.parquet"



def main():

    print("Loading candidates...")

    df = pd.read_parquet(INPUT_FILE)


    print("Before filtering:")
    print(len(df))


    filtered_df = df[

        # 1. Minimum experience
        (df["experience"] >= 3)


        &


        # 2. Technical role filter
        (
            df["title"]
            .str.contains(
                "Engineer|Developer|Data|AI|ML|Software",
                case=False,
                na=False
            )
        )


        &


        # 3. Active / available candidates
        (
            (df["open_to_work"] == True)
            |
            (df["response_rate"] > 0.2)
        )


        &


        # 4. Reasonable notice period
        (
            df["notice_period"] <= 90
        )

    ]


    print("\nAfter filtering:")
    print(len(filtered_df))


    filtered_df.to_parquet(
        OUTPUT_FILE,
        index=False
    )


    print("\nCreated:")
    print(OUTPUT_FILE)



if __name__ == "__main__":
    main()