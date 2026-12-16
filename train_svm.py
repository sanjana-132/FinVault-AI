import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load data
train_df = pd.read_csv("finvault_train.csv")
test_df = pd.read_csv("finvault_test.csv")

X_train = train_df["Transaction_Text"].astype(str)
y_train = train_df["Category"]

X_test = test_df["Transaction_Text"].astype(str)
y_test = test_df["Category"]

# TF-IDF
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Class-balanced Linear SVM
model = LinearSVC(
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# Predictions
y_pred = model.predict(X_test_tfidf)

# Evaluation
print("\n===== LINEAR SVM RESULTS =====")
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

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))