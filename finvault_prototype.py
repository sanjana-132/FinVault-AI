import os
import re
import subprocess

import pandas as pd

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from dotenv import load_dotenv

# Optional heavy dependencies: present in the full local setup,
# absent in the lightweight cloud deployment (SVM fallback runs there).
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    torch = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None

load_dotenv()


# ============================================================
# FINVAULT CATEGORIES
# ============================================================

CATEGORIES = [
    "Food & Dining",
    "Transportation",
    "Household",
    "Healthcare",
    "Shopping & Personal Care",
    "Subscriptions & Bills",
    "Family & Gifts",
    "Entertainment & Leisure",
    "Other",
    "Investment & Savings"
]


# ============================================================
# DISTILBERT DEEP LEARNING FALLBACK
# ============================================================

DISTILBERT_DIR = "./distilbert_finvault"

DISTILBERT_TOKENIZER = None
DISTILBERT_MODEL = None
DISTILBERT_DEVICE = None


def load_distilbert():

    if torch is None or AutoTokenizer is None:
        print("DistilBERT dependencies not installed; skipping (cloud mode).")
        return

    global DISTILBERT_TOKENIZER
    global DISTILBERT_MODEL
    global DISTILBERT_DEVICE

    try:

        DISTILBERT_TOKENIZER = AutoTokenizer.from_pretrained(
            DISTILBERT_DIR
        )

        DISTILBERT_MODEL = AutoModelForSequenceClassification.from_pretrained(
            DISTILBERT_DIR
        )

        DISTILBERT_DEVICE = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

        DISTILBERT_MODEL.to(DISTILBERT_DEVICE)
        DISTILBERT_MODEL.eval()

        print(
            "DistilBERT deep-learning fallback loaded successfully."
        )

    except Exception as e:

        print(
            "Warning: DistilBERT could not be loaded."
        )

        print(
            "Reason:",
            e
        )


load_distilbert()


# ============================================================
# LOCAL SVM FALLBACK / LEGACY MODEL
# ============================================================

ML_MODEL = None
WORD_VECTORIZER = None
CHAR_VECTORIZER = None


def load_local_svm():

    global ML_MODEL
    global WORD_VECTORIZER
    global CHAR_VECTORIZER

    try:

        df = pd.read_csv(
            "finvault_train.csv"
        )

        df = df.dropna(
            subset=[
                "Transaction_Text",
                "Category"
            ]
        )

        X = df[
            "Transaction_Text"
        ].astype(str)

        y = df[
            "Category"
        ].astype(str)

        WORD_VECTORIZER = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1
        )

        CHAR_VECTORIZER = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1
        )

        X_word = WORD_VECTORIZER.fit_transform(
            X
        )

        X_char = CHAR_VECTORIZER.fit_transform(
            X
        )

        X_features = hstack([
            X_word,
            X_char
        ])

        ML_MODEL = LinearSVC(
            class_weight="balanced",
            random_state=42
        )

        ML_MODEL.fit(
            X_features,
            y
        )

        print(
            "Local SVM loaded successfully."
        )

    except Exception as e:

        print(
            "Warning: local SVM could not be loaded."
        )

        print(
            "Reason:",
            e
        )


load_local_svm()


# ============================================================
# BASIC ENTITY EXTRACTION
# ============================================================

def extract_amount(text):

    text = text.strip()

    currency_patterns = [

        r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d{1,2})?)",

        r"([\d,]+(?:\.\d{1,2})?)\s*(?:rs\.?|inr|₹)"

    ]

    for pattern in currency_patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:

            try:

                return float(
                    match.group(1).replace(",", "")
                )

            except ValueError:

                pass

    contextual_patterns = [

        r"\b([\d,]+(?:\.\d{1,2})?)\s+(?:at|to|on|for|paid|spent|charged)\b",

        r"\b(?:paid|spent|charged|cost|amount)\s+([\d,]+(?:\.\d{1,2})?)\b"

    ]

    for pattern in contextual_patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:

            try:

                return float(
                    match.group(1).replace(",", "")
                )

            except ValueError:

                pass

    numbers = re.findall(
        r"\b\d+(?:,\d{3})*(?:\.\d{1,2})?\b",
        text
    )

    candidates = []

    for number in numbers:

        try:

            value = float(
                number.replace(",", "")
            )

            if 1900 <= value <= 2100:
                continue

            candidates.append(value)

        except ValueError:

            continue

    if len(candidates) == 1:

        return candidates[0]

    return None


def detect_transaction_type(text):

    lower = text.lower()

    debit_words = [
        "debited",
        "debit",
        "spent",
        "paid",
        "payment",
        "purchase",
        "bought",
        "charged"
    ]

    credit_words = [
        "credited",
        "credit",
        "received",
        "salary",
        "refund",
        "cashback"
    ]

    if any(
        word in lower
        for word in credit_words
    ):

        return "Credit"

    if any(
        word in lower
        for word in debit_words
    ):

        return "Debit"

    return "Debit"


def extract_merchant(text):

    patterns = [

        r"(?:at|to|from)\s+([A-Za-z0-9 &.'-]+)",

        r"(?:merchant|shop|store)\s*[:\-]\s*([A-Za-z0-9 &.'-]+)"

    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:

            merchant = match.group(1).strip()

            merchant = re.sub(
                r"\s+",
                " ",
                merchant
            )

            return merchant

    return None


# ============================================================
# GEMMA PROMPT
# ============================================================

def build_prompt(transaction_text):

    categories = "\n".join(
        f"- {category}"
        for category in CATEGORIES
    )

    return f"""
You are the transaction categorization engine for FinVault.

Categorize the following transaction into exactly ONE category.

Allowed categories:

{categories}

Transaction:
{transaction_text}

Rules:
- Food and restaurant purchases → Food & Dining
- Travel, taxi, metro, bus and fuel → Transportation
- Household goods and home expenses → Household
- Medical and healthcare expenses → Healthcare
- Shopping, clothing, cosmetics and personal purchases → Shopping & Personal Care
- Bills and subscriptions → Subscriptions & Bills
- Gifts and family-related expenses → Family & Gifts
- Movies, games, events and leisure → Entertainment & Leisure
- Investments, mutual funds, savings and insurance → Investment & Savings
- Use Other only when the transaction does not clearly fit another category.

Return ONLY the category name.
"""


# ============================================================
# GEMMA CATEGORIZATION
# ============================================================

def categorize_with_gemma(transaction_text):

    import shutil
    if os.environ.get("FINVAULT_DISABLE_OLLAMA") == "1" or shutil.which("ollama") is None:
        raise RuntimeError("Ollama is not available in this deployment.")

    prompt = build_prompt(
        transaction_text
    )

    result = subprocess.run(
        [
            "ollama",
            "run",
            "gemma3:4b-it-qat",
            prompt
        ],
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:

        raise RuntimeError(
            result.stderr.strip()
            or "Ollama returned an error."
        )

    output = result.stdout.strip()

    for category in sorted(
        CATEGORIES,
        key=len,
        reverse=True
    ):

        if output.lower() == category.lower():

            return category

    for category in sorted(
        CATEGORIES,
        key=len,
        reverse=True
    ):

        if category.lower() in output.lower():

            return category

    raise ValueError(
        f"Gemma returned an unexpected category: {output}"
    )


# ============================================================
# DISTILBERT CATEGORIZATION
# ============================================================

def categorize_with_distilbert(transaction_text):

    if (
        torch is None
        or DISTILBERT_MODEL is None
        or DISTILBERT_TOKENIZER is None
    ):

        raise RuntimeError(
            "DistilBERT model is not available."
        )

    inputs = DISTILBERT_TOKENIZER(
        transaction_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )

    inputs = {
        key: value.to(DISTILBERT_DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = DISTILBERT_MODEL(
            **inputs
        )

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    prediction_id = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence_score = probabilities[
        0
    ][
        prediction_id
    ].item()

    category = DISTILBERT_MODEL.config.id2label[
        prediction_id
    ]

    if confidence_score >= 0.75:

        confidence = "High"

    elif confidence_score >= 0.50:

        confidence = "Medium"

    else:

        confidence = "Low"

    return category, confidence


# ============================================================
# SVM CATEGORIZATION
# ============================================================

def categorize_with_svm(transaction_text):

    if (
        ML_MODEL is None
        or WORD_VECTORIZER is None
        or CHAR_VECTORIZER is None
    ):

        return "Other", "Low"

    X_word = WORD_VECTORIZER.transform(
        [transaction_text]
    )

    X_char = CHAR_VECTORIZER.transform(
        [transaction_text]
    )

    X_features = hstack([
        X_word,
        X_char
    ])

    prediction = ML_MODEL.predict(
        X_features
    )[0]

    decision_scores = ML_MODEL.decision_function(
        X_features
    )[0]

    sorted_scores = sorted(
        decision_scores,
        reverse=True
    )

    margin = (
        sorted_scores[0]
        - sorted_scores[1]
        if len(sorted_scores) > 1
        else 0
    )

    if margin >= 0.20:

        confidence = "High"

    elif margin >= 0.08:

        confidence = "Medium"

    else:

        confidence = "Low"

    return prediction, confidence


# ============================================================
# COMPLETE FINVAULT CATEGORIZATION
# ============================================================

def categorize_transaction(transaction_text):

    transaction_text = transaction_text.strip()

    amount = extract_amount(
        transaction_text
    )

    transaction_type = detect_transaction_type(
        transaction_text
    )

    merchant = extract_merchant(
        transaction_text
    )

    # --------------------------------------------------------
    # PRIMARY: GEMMA 3 4B
    # --------------------------------------------------------

    try:

        category = categorize_with_gemma(
            transaction_text
        )

        return {
            "merchant": merchant,
            "amount": amount,
            "type": transaction_type,
            "category": category,
            "confidence": "High",
            "method": "Gemma 3 4B (Local AI)",
            "status": "Confirmed"
        }

    except Exception as gemma_error:

        print(
            "\nGemma unavailable. "
            "Using DistilBERT fallback."
        )

        print(
            "Reason:",
            gemma_error
        )

    # --------------------------------------------------------
    # SECONDARY: DISTILBERT
    # --------------------------------------------------------

    try:

        category, confidence = categorize_with_distilbert(
            transaction_text
        )

        status = (
            "Needs Review"
            if confidence == "Low"
            else "Confirmed"
        )

        return {
            "merchant": merchant,
            "amount": amount,
            "type": transaction_type,
            "category": category,
            "confidence": confidence,
            "method": "DistilBERT (Deep Learning Fallback)",
            "status": status
        }

    except Exception as distilbert_error:

        print(
            "\nDistilBERT unavailable."
        )

        print(
            "Reason:",
            distilbert_error
        )

    # --------------------------------------------------------
    # FINAL FALLBACK: SVM
    # --------------------------------------------------------

    category, confidence = categorize_with_svm(
        transaction_text
    )

    status = (
        "Needs Review"
        if confidence == "Low"
        else "Confirmed"
    )

    return {
        "merchant": merchant,
        "amount": amount,
        "type": transaction_type,
        "category": category,
        "confidence": confidence,
        "method": "TF-IDF + Linear SVM (Final Fallback)",
        "status": status
    }


# ============================================================
# TERMINAL DISPLAY
# ============================================================

def print_result(result):

    print(
        "\n----- FINVAULT RESULT -----"
    )

    print(
        "Merchant :",
        result["merchant"]
        or "Not detected"
    )

    if result["amount"] is not None:

        print(
            "Amount   : ₹{:,.2f}".format(
                result["amount"]
            )
        )

    else:

        print(
            "Amount   : Not detected"
        )

    print(
        "Type     :",
        result["type"]
    )

    print(
        "Category :",
        result["category"]
    )

    print(
        "Confidence:",
        result["confidence"]
    )

    print(
        "Method   :",
        result["method"]
    )

    print(
        "Status   :",
        result["status"]
    )
