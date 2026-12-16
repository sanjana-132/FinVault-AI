import pandas as pd

path = "Daily Household Transactions.csv"

df = pd.read_csv(path)

expense_df = df[df["Income/Expense"] == "Expense"].copy()

print("Expense records:", len(expense_df))

print("\n===== EXPENSE CATEGORY COUNTS =====")
print(expense_df["Category"].value_counts())

print("\n===== CATEGORIES WITH FEWER THAN 10 RECORDS =====")
counts = expense_df["Category"].value_counts()
print(counts[counts < 10])