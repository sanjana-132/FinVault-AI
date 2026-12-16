import pandas as pd

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


train_df = pd.read_csv("finvault_train.csv")
test_df = pd.read_csv("finvault_test.csv")

X_train_text = train_df["Transaction_Text"].astype(str)
y_train = train_df["Category"]

X_test_text = test_df["Transaction_Text"].astype(str)
y_test = test_df["Category"]


# Word-level TF-IDF
word_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1
)

X_train_word = word_vectorizer.fit_transform(X_train_text)
X_test_word = word_vectorizer.transform(X_test_text)


# Character-level TF-IDF
char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1
)

X_train_char = char_vectorizer.fit_transform(X_train_text)
X_test_char = char_vectorizer.transform(X_test_text)


# Combine word + character features
X_train = hstack([X_train_word, X_train_char])
X_test = hstack([X_test_word, X_test_char])


# Same classifier as our best baseline
model = LinearSVC(
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print("\n===== WORD + CHARACTER TF-IDF + LINEAR SVM =====")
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