import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


df = pd.read_csv("finvault_train.csv")

X = df["Transaction_Text"].astype(str)
y = df["Category"]

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1
        )
    ),
    (
        "svm",
        LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    )
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_validate(
    pipeline,
    X,
    y,
    cv=cv,
    scoring={
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted"
    },
    n_jobs=-1
)

print("===== 5-FOLD CROSS-VALIDATION =====")

print(
    "Accuracy:",
    scores["test_accuracy"].mean(),
    "+/-",
    scores["test_accuracy"].std()
)

print(
    "Macro F1:",
    scores["test_macro_f1"].mean(),
    "+/-",
    scores["test_macro_f1"].std()
)

print(
    "Weighted F1:",
    scores["test_weighted_f1"].mean(),
    "+/-",
    scores["test_weighted_f1"].std()
)