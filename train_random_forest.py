import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

train_df = pd.read_csv("finvault_train.csv")
test_df = pd.read_csv("finvault_test.csv")

X_train = train_df["Transaction_Text"].astype(str)
y_train = train_df["Category"]

X_test = test_df["Transaction_Text"].astype(str)
y_test = test_df["Category"]

# Same TF-IDF representation used by our other models
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

print("\n===== RANDOM FOREST RESULTS =====")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(
    classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0
    )
)