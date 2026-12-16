import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("finvault_final_ml.csv")

# Remove the very small Investment & Savings class
df = df[df["Category"] != "Investment & Savings"].copy()

print("===== DATASET BEFORE SPLIT =====")
print("Rows:", len(df))
print("\nCategories:")
print(df["Category"].value_counts())

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Category"]
)

# Verify no exact text overlap
overlap = set(train_df["Transaction_Text"]) & set(test_df["Transaction_Text"])

print("\n===== SPLIT =====")
print("Training:", len(train_df))
print("Testing :", len(test_df))
print("Exact train/test text overlap:", len(overlap))

print("\nTraining distribution:")
print(train_df["Category"].value_counts())

print("\nTesting distribution:")
print(test_df["Category"].value_counts())

train_df.to_csv("finvault_train.csv", index=False)
test_df.to_csv("finvault_test.csv", index=False)

print("\nSaved:")
print("finvault_train.csv")
print("finvault_test.csv")