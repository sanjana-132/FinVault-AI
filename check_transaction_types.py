import pandas as pd

path = "Daily Household Transactions.csv"

df = pd.read_csv(path)

print("===== INCOME / EXPENSE / TRANSFER =====")
print(df["Income/Expense"].value_counts())

print("\n===== CATEGORY BY TRANSACTION TYPE =====")
print(
    pd.crosstab(
        df["Income/Expense"],
        df["Category"]
    ).to_string()
)