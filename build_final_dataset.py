from pathlib import Path
import pandas as pd

SOURCE = Path("Daily Household Transactions.csv")

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {SOURCE}. Place the CSV in the project folder."
    )

df = pd.read_csv(SOURCE)

# 1. Keep expense transactions only
df = df[df["Income/Expense"] == "Expense"].copy()

# 2. Map original categories to FinVault categories
category_map = {
    "Food": "Food & Dining",
    "Transportation": "Transportation",
    "Household": "Household",
    "subscription": "Subscriptions & Bills",
    "Other": "Other",

    "Investment": "Investment & Savings",
    "Recurring Deposit": "Investment & Savings",
    "Public Provident Fund": "Investment & Savings",

    "Health": "Healthcare",

    "Family": "Family & Gifts",
    "Gift": "Family & Gifts",

    "Apparel": "Shopping & Personal Care",
    "Beauty": "Shopping & Personal Care",
    "Grooming": "Shopping & Personal Care",

    "Education": "Other",
    "Self-development": "Other",

    "Festivals": "Entertainment & Leisure",
    "Culture": "Entertainment & Leisure",
    "Tourism": "Entertainment & Leisure",
    "Social Life": "Entertainment & Leisure",

    "Money transfer": "Other",

    "maid": "Household",
    "Cook": "Household",
    "garbage disposal": "Household",
    "water (jar /tanker)": "Household",
    "Rent": "Household",
    "Documents": "Household"
}

df["Category"] = df["Category"].map(category_map)

# 3. Remove rows without a usable text description
df = df.dropna(subset=["Note"]).copy()

# 4. Keep only what we need for the first ML experiment
df = df[["Note", "Category"]].rename(
    columns={"Note": "Transaction_Text"}
)

# 5. Remove duplicates based on the actual text
df = df.drop_duplicates(subset=["Transaction_Text"])

# 6. Remove any unexpected unmapped categories
df = df.dropna(subset=["Category"])

# 7. Save final dataset
df.to_csv("finvault_final_ml.csv", index=False)

print("===== FINAL DATASET =====")
print("Rows:", len(df))
print("\nCategory distribution:")
print(df["Category"].value_counts())

print("\nCategories:")
print(sorted(df["Category"].unique()))

print("\nMissing values:")
print(df.isnull().sum())

print("\nSaved as: finvault_final_ml.csv")