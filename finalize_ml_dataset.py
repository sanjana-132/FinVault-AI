import pandas as pd

df = pd.read_csv("finvault_ml_dataset.csv")

# Final category mapping for the ML experiment
final_map = {
    "Household Services": "Household",
    "Education & Development": "Other"
}

# Apply mapping
df["Category"] = df["Category"].replace(final_map)

# Remove Transfers from the expense-category model
df = df[df["Category"] != "Transfers"].copy()

# Remove duplicate transaction texts
df = df.drop_duplicates(subset=["Transaction_Text"]).reset_index(drop=True)

print("===== FINAL DATASET =====")
print("Rows:", len(df))

print("\nCategory distribution:")
print(df["Category"].value_counts())

print("\nCategories:", sorted(df["Category"].unique()))

print("\nMissing values:")
print(df.isnull().sum())

df.to_csv("finvault_final_ml.csv", index=False)

print("\nSaved as: finvault_final_ml.csv")