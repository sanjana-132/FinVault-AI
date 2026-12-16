import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# Load training data
train_df = pd.read_csv("finvault_train.csv")

X_train = train_df["Transaction_Text"].astype(str)
y_train = train_df["Category"]

# Word TF-IDF
word_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1
)

X_train_word = word_vectorizer.fit_transform(X_train)

# Character TF-IDF
char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1
)

X_train_char = char_vectorizer.fit_transform(X_train)

# Combine features
from scipy.sparse import hstack

X_train_features = hstack([
    X_train_word,
    X_train_char
])

# Train best model
model = LinearSVC(
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_features, y_train)


# FinVault-style transaction descriptions
test_transactions = [
    "Swiggy food delivery payment",
    "Netmeds pharmacy purchase",
    "Uber cab ride payment",
    "IRCTC train ticket booking",
    "BESCOM electricity bill payment",
    "Zerodha investment transaction",
    "Netflix monthly subscription",
    "Amazon household purchase"
]

# Transform new transactions
test_word = word_vectorizer.transform(test_transactions)
test_char = char_vectorizer.transform(test_transactions)

test_features = hstack([
    test_word,
    test_char
])

predictions = model.predict(test_features)

print("\n===== FINVAULT PIPELINE TEST =====\n")

for transaction, prediction in zip(
    test_transactions,
    predictions
):
    print(f"Transaction : {transaction}")
    print(f"Predicted   : {prediction}")
    print("-" * 60)