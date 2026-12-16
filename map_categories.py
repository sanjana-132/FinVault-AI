import pandas as pd

path = "Daily Household Transactions.csv"

df = pd.read_csv(path)

# Keep only expenses
df = df[df["Income/Expense"] == "Expense"].copy()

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

    "Education": "Education & Development",
    "Self-development": "Education & Development",

    "Festivals": "Entertainment & Leisure",
    "Culture": "Entertainment & Leisure",
    "Tourism": "Entertainment & Leisure",
    "Social Life": "Entertainment & Leisure",

    "Money transfer": "Transfers",

    "maid": "Household Services",
    "Cook": "Household Services",
    "garbage disposal": "Household Services",
    "water (jar /tanker)": "Household Services",
    "Rent": "Household Services",
    "Documents": "Household Services"
}

df["FinVault_Category"] = df["Category"].map(category_map)

print("===== CATEGORY COUNTS =====")
print(df["FinVault_Category"].value_counts())

print("\n===== UNMAPPED CATEGORIES =====")
print(df[df["FinVault_Category"].isna()]["Category"].value_counts())

print("\nTotal expense records:", len(df))

# Save temporarily
df.to_csv("finvault_expenses_mapped.csv", index=False)

print("\nSaved as: finvault_expenses_mapped.csv")