import pandas as pd

path = "Daily Household Transactions.csv"

df = pd.read_csv(path)

for category, group in df.groupby("Category"):
    print(f"\n===== {category} ({len(group)} records) =====")

    samples = (
        group["Note"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .head(5)
    )

    for note in samples:
        print("-", note)