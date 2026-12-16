import pandas as pd

df = pd.read_csv("finvault_expenses_mapped.csv")

# Keep rows with transaction descriptions
df = df.dropna(subset=["Note"]).copy()

# Remove exact duplicate rows
df = df.drop_duplicates()

# Keep only fields needed for our first ML experiment
ml_df = df[["Note", "FinVault_Category"]].copy()

ml_df = ml_df.rename(columns={
    "Note": "Transaction_Text",
    "FinVault_Category": "Category"
})

print("===== FINAL ML DATASET =====")
print("Rows:", len(ml_df))
print("Columns:", list(ml_df.columns))

print("\nCategory distribution:")
print(ml_df["Category"].value_counts())

ml_df.to_csv("finvault_ml_dataset.csv", index=False)

print("\nSaved as: finvault_ml_dataset.csv")