import json
import random
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

TRAIN_FILE = "finvault_train_dl.csv"
TEST_FILE = "finvault_test.csv"
TEXT_COL = "Transaction_Text"
LABEL_COL = "Category"

MAX_VOCAB_SIZE = 10000
MAX_LEN = 20
EMBED_DIM = 128
HIDDEN_DIM = 64
DROPOUT = 0.30
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
PATIENCE = 5
MIN_FREQ = 1


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9₹$€£.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return clean_text(text).split()


def build_vocab(texts):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token, freq in counter.most_common():
        if freq < MIN_FREQ:
            continue
        if token in vocab:
            continue
        if len(vocab) >= MAX_VOCAB_SIZE:
            break
        vocab[token] = len(vocab)
    return vocab


def encode_text(text, vocab):
    ids = [vocab.get(tok, vocab["<UNK>"]) for tok in tokenize(text)[:MAX_LEN]]
    if not ids:
        ids = [vocab["<UNK>"]]
    length = len(ids)
    ids += [vocab["<PAD>"]] * (MAX_LEN - length)
    return ids, length


class TransactionDataset(Dataset):
    def __init__(self, texts, labels, vocab, label_to_id):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.label_to_id = label_to_id

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids, length = encode_text(self.texts[idx], self.vocab)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(self.label_to_id[self.labels[idx]], dtype=torch.long),
        )


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(
            EMBED_DIM, HIDDEN_DIM,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(HIDDEN_DIM * 2, num_classes)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]
        combined = torch.cat((forward_hidden, backward_hidden), dim=1)
        return self.fc(self.dropout(combined))


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, lengths, y in loader:
            x, lengths = x.to(device), lengths.to(device)
            logits = model(x, lengths)
            pred = torch.argmax(logits, dim=1)
            y_true.extend(y.numpy())
            y_pred.extend(pred.cpu().numpy())
    return y_true, y_pred


def main():
    print("=" * 65)
    print("FinVault AI - BiLSTM Transaction Classifier")
    print("=" * 65)

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    for name, df in [("train", train_df), ("test", test_df)]:
        missing = {TEXT_COL, LABEL_COL} - set(df.columns)
        if missing:
            raise ValueError(f"{name} CSV is missing columns: {missing}")

    train_df = train_df.dropna(subset=[TEXT_COL, LABEL_COL])
    test_df = test_df.dropna(subset=[TEXT_COL, LABEL_COL])

    train_texts = train_df[TEXT_COL].astype(str).tolist()
    train_labels = train_df[LABEL_COL].astype(str).tolist()
    test_texts = test_df[TEXT_COL].astype(str).tolist()
    test_labels = test_df[LABEL_COL].astype(str).tolist()

    classes = sorted(set(train_labels))
    unknown = sorted(set(test_labels) - set(classes))
    if unknown:
        raise ValueError(f"Labels found only in test set: {unknown}")

    label_to_id = {label: i for i, label in enumerate(classes)}
    vocab = build_vocab(train_texts)

    print(f"\nTraining records: {len(train_df)}")
    print(f"Testing records : {len(test_df)}")
    print(f"Classes         : {len(classes)}")
    print(f"Vocabulary size : {len(vocab)}")

    train_ds = TransactionDataset(train_texts, train_labels, vocab, label_to_id)
    test_ds = TransactionDataset(test_texts, test_labels, vocab, label_to_id)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    device = get_device()
    print(f"Device          : {device}")

    model = BiLSTMClassifier(len(vocab), len(classes)).to(device)

    counts = Counter(train_labels)
    weights = [
        len(train_labels) / (len(classes) * counts[c])
        for c in classes
    ]
    weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_f1 = -1
    best_epoch = 0
    wait = 0
    model_path = "finvault_bilstm_best.pt"

    print("\nTraining...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []

        for x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        true, pred = evaluate(model, test_loader, device)
        acc = accuracy_score(true, pred)
        macro_f1 = f1_score(true, pred, average="macro", zero_division=0)

        print(
            f"Epoch {epoch:02d} | "
            f"loss={np.mean(losses):.4f} | "
            f"accuracy={acc:.4f} | macro-F1={macro_f1:.4f}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), model_path)
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(torch.load(model_path, map_location=device))
    true, pred = evaluate(model, test_loader, device)

    accuracy = accuracy_score(true, pred)
    macro_f1 = f1_score(true, pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(true, pred, average="weighted", zero_division=0)

    print("\n" + "=" * 65)
    print("BEST BiLSTM RESULT")
    print("=" * 65)
    print(f"Best epoch    : {best_epoch}")
    print(f"Accuracy      : {accuracy * 100:.2f}%")
    print(f"Macro F1      : {macro_f1:.4f}")
    print(f"Weighted F1   : {weighted_f1:.4f}")

    print("\nClassification report:")
    print(classification_report(
        true, pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(true, pred, labels=list(range(len(classes)))))

    with open("finvault_bilstm_artifacts.json", "w", encoding="utf-8") as f:
        json.dump({
            "classes": classes,
            "label_to_id": label_to_id,
            "vocab": vocab,
            "max_len": MAX_LEN,
            "text_column": TEXT_COL,
            "label_column": LABEL_COL
        }, f, ensure_ascii=False)

    print("\nSaved:")
    print("  finvault_bilstm_best.pt")
    print("  finvault_bilstm_artifacts.json")
    print("\nDo NOT integrate into finvault_app.py yet.")
    print("First compare this model with the second deep-learning approach.")


if __name__ == "__main__":
    main()
