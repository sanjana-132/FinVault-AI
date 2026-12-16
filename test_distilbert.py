import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "./distilbert_finvault"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)
model.eval()

transactions = [
    "Chicken biryani and coke",
    "Uber ride to college",
    "Amazon shopping order",
    "Netflix monthly subscription",
    "Doctor consultation fee",
    "Bought groceries and vegetables",
    "Movie tickets with friends",
    "Gift for my sister",
    "Electricity bill payment",
    "Mutual fund investment"
]

print("\nDISTILBERT UNSEEN TRANSACTION TEST")
print("-" * 50)

for text in transactions:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)
    prediction = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][prediction].item()

    label = model.config.id2label[prediction]

    print(f"{text}")
    print(f"→ {label} ({confidence * 100:.2f}%)")
    print()

