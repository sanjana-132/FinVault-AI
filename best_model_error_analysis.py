import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


train_df = pd.read_csv("finvault_train.csv")
test_df = pd.read_csv("finvault_test.csv")

X_train = train_df["Transaction_Text"].astype(str)
y_train = train_df["Category"]

X_test = test_df["Transaction_Text"].astype(str)
y_test = test_df["Category"]


# Word TF-IDF
word_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1
)

X_train_word = word_vectorizer.fit_transform(X_train)
X_test_word = word_vectorizer.transform(X_test)


# Character TF-IDF
char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1
)

X_train_char = char_vectorizer.fit_transform(X_train)
X_test_char = char_vectorizer.transform(X_test)


# Combine features
X_train_features = hstack([
    X_train_word,
    X_train_char
])

X_test_features = hstack([
    X_test_word,
    X_test_char
])


# Best model
model = LinearSVC(
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_features, y_train)

y_pred = model.predict(X_test_features)


# Create result table
results = pd.DataFrame({
    "Transaction_Text": X_test,
    "Actual": y_test,
    "Predicted": y_pred
})


print("\n===== BEST MODEL ERROR ANALYSIS =====")

for category in sorted(y_test.unique()):

    errors = results[
        (results["Actual"] == category) &
        (results["Predicted"] != category)
    ]

    print(f"\n===== ACTUAL: {category} =====")
    print("Errors:", len(errors))

    for _, row in errors.head(5).iterrows():
        print("Text     :", row["Transaction_Text"])
        print("Predicted:", row["Predicted"])
        print("-" * 60)