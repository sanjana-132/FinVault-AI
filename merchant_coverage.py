import pandas as pd
import re

df = pd.read_csv("finvault_train.csv")

# Common merchant/entity names visible in our transaction data
merchant_keywords = [
    "swiggy", "zomato", "uber", "ola", "rapido",
    "amazon", "flipkart", "myntra", "meesho",
    "netmeds", "pharmeasy", "practo",
    "irctc", "makemytrip", "cleartrip",
    "zerodha", "upstox",
    "netflix", "youtube", "spotify",
    "big bazaar", "reliance",
    "dominos", "mcdonald", "pvr", "inox"
]

print("===== MERCHANT / ENTITY COVERAGE =====\n")

total = len(df)
matched_rows = 0

for merchant in merchant_keywords:
    mask = df["Transaction_Text"].str.contains(
        re.escape(merchant),
        case=False,
        na=False
    )

    count = mask.sum()

    if count > 0:
        matched_rows += count
        categories = df.loc[mask, "Category"].value_counts().to_dict()

        print(
            f"{merchant:15} | "
            f"records={count:3} | "
            f"categories={categories}"
        )

print("\nTotal training records:", total)

print(
    "Records containing at least one listed merchant:",
    df["Transaction_Text"].apply(
        lambda x: any(
            re.search(re.escape(m), str(x), re.IGNORECASE)
            for m in merchant_keywords
        )
    ).sum()
)