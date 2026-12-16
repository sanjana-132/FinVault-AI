import json
import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

TRAIN_FILE = "finvault_train_dl.csv"
TEST_FILE = "finvault_test.csv"

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "./distilbert_finvault"

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

label_encoder = LabelEncoder()

all_labels = pd.concat([
    train_df["Category"],
    test_df["Category"]
]).unique()

label_encoder.fit(all_labels)

train_df["label"] = label_encoder.transform(train_df["Category"])
test_df["label"] = label_encoder.transform(test_df["Category"])

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class TransactionDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts.tolist(),
            truncation=True,
            padding=True,
            max_length=64
        )
        self.labels = labels.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx])
        return item


train_dataset = TransactionDataset(
    train_df["Transaction_Text"],
    train_df["label"]
)

test_dataset = TransactionDataset(
    test_df["Transaction_Text"],
    test_df["label"]
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_encoder.classes_),
    id2label={
        i: label for i, label in enumerate(label_encoder.classes_)
    },
    label2id={
        label: i for i, label in enumerate(label_encoder.classes_)
    }
)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        )
    }


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    logging_steps=20,
    report_to="none"
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Classes:", len(label_encoder.classes_))
print("Classes:", list(label_encoder.classes_))

trainer.train()

results = trainer.evaluate()

print("\nFinal Evaluation:")
print(results)

predictions = trainer.predict(test_dataset)

predicted_labels = np.argmax(predictions.predictions, axis=1)
true_labels = predictions.label_ids

print("\nAccuracy:",
      accuracy_score(true_labels, predicted_labels))

print("\nClassification Report:")
print(
    classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

print("\nSaving model...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

with open("distilbert_artifacts.json", "w") as f:
    json.dump(
        {
            "model_name": MODEL_NAME,
            "classes": label_encoder.classes_.tolist()
        },
        f,
        indent=2
    )

print("DistilBERT model saved successfully.")
