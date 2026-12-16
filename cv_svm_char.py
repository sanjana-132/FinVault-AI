import pandas as pd

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score


df = pd.read_csv("finvault_train.csv")

X = df["Transaction_Text"].astype(str)
y = df["Category"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

accuracies = []
macro_f1s = []
weighted_f1s = []


for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # Word TF-IDF
    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1
    )

    X_train_word = word_vectorizer.fit_transform(X_train)
    X_val_word = word_vectorizer.transform(X_val)

    # Character TF-IDF
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1
    )

    X_train_char = char_vectorizer.fit_transform(X_train)
    X_val_char = char_vectorizer.transform(X_val)

    # Combine features
    X_train_features = hstack([
        X_train_word,
        X_train_char
    ])

    X_val_features = hstack([
        X_val_word,
        X_val_char
    ])

    # Class-balanced Linear SVM
    model = LinearSVC(
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train_features, y_train)

    y_pred = model.predict(X_val_features)

    accuracies.append(
        accuracy_score(y_val, y_pred)
    )

    macro_f1s.append(
        f1_score(y_val, y_pred, average="macro")
    )

    weighted_f1s.append(
        f1_score(y_val, y_pred, average="weighted")
    )

    print(f"Fold {fold}:")
    print(f"  Accuracy : {accuracies[-1]:.4f}")
    print(f"  Macro F1 : {macro_f1s[-1]:.4f}")
    print(f"  Weighted F1: {weighted_f1s[-1]:.4f}")


print("\n===== 5-FOLD CROSS-VALIDATION =====")

print(
    f"Accuracy: {sum(accuracies)/len(accuracies):.4f} "
    f"+/- {pd.Series(accuracies).std():.4f}"
)

print(
    f"Macro F1: {sum(macro_f1s)/len(macro_f1s):.4f} "
    f"+/- {pd.Series(macro_f1s).std():.4f}"
)

print(
    f"Weighted F1: {sum(weighted_f1s)/len(weighted_f1s):.4f} "
    f"+/- {pd.Series(weighted_f1s).std():.4f}"
)