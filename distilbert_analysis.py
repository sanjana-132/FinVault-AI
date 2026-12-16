import pandas as pd
import numpy as np
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

TEST_FILE = "finvault_test.csv"
MODEL_DIR = "./distilbert_finvault"

test_df = pd.read_csv(TEST_FILE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model.to(device)
model.eval()

texts = test_df["Transaction_Text"].tolist()

true_labels = []

for label in test_df["Category"]:
    true_labels.append(model.config.label2id[label])

predicted_labels = []

for text in texts:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    prediction = torch.argmax(
        outputs.logits,
        dim=1
    ).item()

    predicted_labels.append(prediction)


class_ids = sorted(model.config.id2label.keys())
class_names = [
    model.config.id2label[i]
    for i in class_ids
]

print("\nDISTILBERT FINAL ANALYSIS")
print("=" * 60)

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

macro_f1 = f1_score(
    true_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    true_labels,
    predicted_labels,
    average="weighted",
    zero_division=0
)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        true_labels,
        predicted_labels,
        labels=class_ids,
        target_names=class_names,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=class_ids
)

print(cm)

print("\nCLASS ORDER")
print("=" * 60)

for i, name in enumerate(class_names):
    print(f"{i}: {name}")
