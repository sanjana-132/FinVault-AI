import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timedelta
from statistics import median

try:
    import ollama
except ImportError:
    ollama = None  # cloud deployment: receipt AI runs only locally

from flask import (
    Flask,
    Response,
    render_template_string,
    request,
    redirect,
    url_for,
)

from finvault_prototype import categorize_transaction

from database import (
    init_db,
    save_transaction,
    save_receipt,
    get_transactions,
    get_receipts,
    delete_transactions,
)


# ============================================================
# APP SETUP
# ============================================================

app = Flask(__name__)
init_db()


def seed_demo_data_if_empty():
    """Live demo only (FINVAULT_DEMO_SEED=1): sample transactions so
    visitors see a working dashboard. Never runs locally by default."""
    if os.environ.get("FINVAULT_DEMO_SEED") != "1":
        return
    try:
        if get_transactions(limit=1):
            return
    except Exception:
        return
    samples = [
        ("Swiggy", 349, "Food & Dining", 1),
        ("Uber", 212, "Transportation", 1),
        ("Netflix", 199, "Subscriptions & Bills", 2),
        ("Apollo Pharmacy", 540, "Healthcare", 3),
        ("BigBasket", 1240, "Household", 4),
        ("Zomato", 425, "Food & Dining", 5),
        ("Amazon", 1599, "Shopping & Personal Care", 6),
        ("Metro Card Recharge", 300, "Transportation", 7),
        ("BookMyShow", 500, "Entertainment & Leisure", 8),
        ("SIP Mutual Fund", 5000, "Investment & Savings", 9),
    ]
    for merchant, amount, category, days_ago in samples:
        created = (datetime.now() - timedelta(days=days_ago)).isoformat(sep=" ", timespec="seconds")
        save_transaction(
            merchant=merchant, amount=amount, transaction_type="Debit",
            category=category, confidence="High",
            method="TF-IDF + Linear SVM (Final Fallback)",
            status="Confirmed", source="demo", raw_text=f"{merchant} {amount}",
            created_at=created,
        )


seed_demo_data_if_empty()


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
    "Investment & Savings",
]


def categorize_receipt(ocr_text, merchant="", items=None,
                        suggested_category="Other"):
    """Fast rule-based receipt categorization with an AI fallback."""

    item_names = []

    for item in items or []:
        if isinstance(item, str):
            item_names.append(item)
        elif isinstance(item, dict):
            name = (
                item.get("name")
                or item.get("product")
                or item.get("item")
                or ""
            )
            if name:
                item_names.append(str(name))

    item_text = " ".join(item_names).lower()
    merchant_text = str(merchant or "").lower()
    full_text = f"{item_text} {merchant_text} {ocr_text}".lower()

    rules = [
        ("Healthcare", [
            "pharmacy", "prescription", "medicine", "medication",
            "hospital", "clinic", "dentist", "dental", "medical",
            "doctor", "drugstore"
        ]),
        ("Transportation", [
            "uber", "lyft", "taxi", "metro", "fuel station",
            "petrol", "diesel", "parking", "toll road",
            "airline", "train ticket", "bus ticket"
        ]),
        ("Subscriptions & Bills", [
            "netflix", "spotify", "electricity bill",
            "internet bill", "phone bill", "mobile recharge",
            "subscription", "broadband"
        ]),
        ("Investment & Savings", [
            "mutual fund", "fixed deposit", "recurring deposit",
            "stock investment", "sip investment"
        ]),
        ("Shopping & Personal Care", [
            "clothing", "apparel", "footwear", "shoes",
            "cosmetics", "makeup", "salon", "haircut",
            "grooming", "beauty products"
        ]),
        ("Household", [
            "hardware store", "home improvement", "furniture",
            "appliance", "cleaning supplies", "kitchenware",
            "paint supplies", "plumbing"
        ]),
        ("Family & Gifts", [
            "gift shop", "gift item", "birthday gift",
            "flowers", "florist"
        ]),
        ("Entertainment & Leisure", [
            "cinema", "movie ticket", "theatre", "concert",
            "bowling", "amusement park", "museum"
        ]),
    ]

    for category, keywords in rules:
        if any(word in full_text for word in keywords):
            return category

    food_keywords = [
        "restaurant", "cafe", "café", "diner", "grill",
        "burger", "pizza", "sushi", "bistro", "bakery",
        "food truck", "eatery", "takeout", "chicken",
        "steak", "shrimp", "prawn", "salmon", "fish",
        "wings", "fries", "rice", "pasta", "noodles",
        "sandwich", "croissant", "coffee", "cappuccino",
        "cappucino", "soda", "coke", "sprite", "empanada",
        "lobster", "cheese", "cornbread", "tostones",
        "mac n cheese", "mac&chz", "food order"
    ]

    if any(word in full_text for word in food_keywords):
        return "Food & Dining"

    valid_categories = set(CATEGORIES)

    if suggested_category in valid_categories:
        return suggested_category

    return "Other"


# ============================================================
# HACKATHON FEATURES: SETTINGS, RISK RULES AND INSIGHTS
# ============================================================

SETTINGS_PATH = os.environ.get("FINVAULT_SETTINGS_PATH") or os.path.join(os.path.dirname(__file__), "finvault_settings.json")

def load_app_settings():
    settings = {"monthly_budget": 0.0, "budget_currency": "INR"}
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as settings_file:
            stored = json.load(settings_file)
        if isinstance(stored, dict):
            settings.update(stored)
    except (OSError, json.JSONDecodeError, TypeError):
        pass

    try:
        settings["monthly_budget"] = max(0.0, float(settings.get("monthly_budget", 0) or 0))
    except (TypeError, ValueError):
        settings["monthly_budget"] = 0.0
    settings["budget_currency"] = str(settings.get("budget_currency") or "INR").upper()[:8]
    return settings

def save_app_settings(settings):
    temporary_path = SETTINGS_PATH + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as settings_file:
        json.dump(settings, settings_file, indent=2)
    os.replace(temporary_path, SETTINGS_PATH)

def safe_amount(value):
    try:
        return float(value) if value is not None and str(value).strip() else None
    except (TypeError, ValueError):
        return None

def parse_transaction_datetime(value):
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    if not value:
        return None
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed
    except ValueError:
        for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y %H:%M:%S"):
            try:
                return datetime.strptime(text[:19], pattern)
            except ValueError:
                continue
    return None

def normalized_merchant(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())

def transaction_currency(transaction):
    return str(transaction.get("currency") or "INR").upper()

def transaction_is_expense(transaction):
    transaction_type = str(
        transaction.get("transaction_type") or transaction.get("type") or "Debit"
    ).strip().lower()
    return transaction_type not in {"credit", "income", "deposit", "refund"}

def assess_transaction_risk(candidate, history):
    """Transparent heuristic flags; these are not proof of fraud."""
    reasons = []
    amount = safe_amount(candidate.get("amount"))
    merchant_key = normalized_merchant(candidate.get("merchant"))
    currency = transaction_currency(candidate)
    candidate_time = parse_transaction_datetime(candidate.get("created_at")) or datetime.now()

    if amount is None or amount <= 0 or not transaction_is_expense(candidate):
        return reasons

    same_currency_history = []
    recent_times = []
    for old in history:
        old_amount = safe_amount(old.get("amount"))
        old_time = parse_transaction_datetime(old.get("created_at"))
        old_currency = transaction_currency(old)
        if old_time and old_time <= candidate_time:
            age = candidate_time - old_time
            if (timedelta(0) <= age <= timedelta(minutes=10)
                    and transaction_is_expense(old)):
                recent_times.append(old_time)
            if age <= timedelta(days=60) and old_currency == currency and old_amount is not None and old_amount > 0 and transaction_is_expense(old):
                same_currency_history.append((old_time, old_amount))

            # Same merchant + same amount + same currency within 24 hours.
            old_merchant = normalized_merchant(old.get("merchant"))
            if (merchant_key and old_merchant == merchant_key and
                    old_currency == currency and old_amount is not None and
                    abs(old_amount - amount) < 0.01 and
                    timedelta(0) <= age <= timedelta(hours=24)):
                duplicate_reason = "Possible duplicate: same merchant and amount recorded within 24 hours."
                if duplicate_reason not in reasons:
                    reasons.append(duplicate_reason)

    # Flag unusually large amounts only when enough personal history exists.
    if len(same_currency_history) >= 5:
        baseline = median(value for _, value in same_currency_history)
        if baseline > 0 and amount >= baseline * 3:
            multiplier = amount / baseline
            reasons.append(
                f"Unusually high amount: about {multiplier:.1f}× your recent median transaction."
            )

    # Three or more transactions within a rolling 10-minute window.
    if len(recent_times) >= 2:
        reasons.append("Rapid activity: three or more transactions occurred within 10 minutes.")

    return reasons

def enrich_transactions(transactions):
    dated = []
    undated = []
    for row in transactions:
        row_copy = dict(row)
        row_time = parse_transaction_datetime(row_copy.get("created_at"))
        if row_time:
            dated.append((row_time, row_copy))
        else:
            undated.append(row_copy)
    dated.sort(key=lambda item: item[0])

    enriched = []
    history = []
    for row_time, row in dated:
        reasons = assess_transaction_risk(row, history)
        row["risk_reasons"] = reasons
        row["risk_level"] = (
            "High" if any("duplicate" in reason.lower() or "rapid activity" in reason.lower() for reason in reasons)
            else ("Medium" if reasons else "Low")
        )
        row["is_flagged"] = bool(reasons) or str(row.get("status") or "").strip().lower() == "needs review"
        enriched.append(row)
        history.append(row)

    for row in undated:
        reasons = []
        row["risk_reasons"] = reasons
        row["risk_level"] = "Low"
        row["is_flagged"] = str(row.get("status") or "").strip().lower() == "needs review"
        enriched.append(row)

    return enriched

def build_spending_insights(transactions, settings):
    now = datetime.now()
    currency_totals = {}
    category_totals = {}
    month_count = 0

    for transaction in transactions:
        created = parse_transaction_datetime(transaction.get("created_at"))
        amount = safe_amount(transaction.get("amount"))
        if not created or created.year != now.year or created.month != now.month or amount is None:
            continue
        month_count += 1
        if not transaction_is_expense(transaction):
            continue
        currency = transaction_currency(transaction)
        currency_totals[currency] = currency_totals.get(currency, 0.0) + amount
        category = str(transaction.get("category") or "Other")
        category_totals.setdefault(currency, {})
        category_totals[currency][category] = category_totals[currency].get(category, 0.0) + amount

    budget_currency = str(settings.get("budget_currency") or "INR").upper()
    monthly_spend = round(currency_totals.get(budget_currency, 0.0), 2)
    budget = float(settings.get("monthly_budget") or 0.0)
    budget_percent = round((monthly_spend / budget) * 100, 1) if budget > 0 else 0.0
    progress_percent = min(100.0, budget_percent)
    remaining = round(budget - monthly_spend, 2) if budget > 0 else None

    selected_categories = category_totals.get(budget_currency, {})
    top_category = max(selected_categories, key=selected_categories.get) if selected_categories else "—"
    largest_category_amount = max(selected_categories.values()) if selected_categories else 0.0
    spending_rows = []
    for category, value in sorted(selected_categories.items(), key=lambda item: item[1], reverse=True):
        share = (value / monthly_spend * 100) if monthly_spend > 0 else 0
        spending_rows.append({"category": category, "amount": round(value, 2), "percent": round(share, 1), "bar_width": round(share, 1)})

    currency_rows = [
        {"currency": currency, "amount": round(value, 2)}
        for currency, value in sorted(currency_totals.items())
    ]

    budget_alert = None
    if budget > 0 and budget_percent >= 100:
        budget_alert = f"Monthly budget exceeded by {abs(remaining):,.2f} {budget_currency}."
    elif budget > 0 and budget_percent >= 80:
        budget_alert = f"You have used {budget_percent:.0f}% of your monthly budget."

    return {
        "monthly_spend": monthly_spend,
        "month_count": month_count,
        "budget_currency": budget_currency,
        "budget": budget,
        "budget_percent": budget_percent,
        "progress_percent": progress_percent,
        "budget_remaining": remaining,
        "top_category": top_category,
        "top_category_amount": round(largest_category_amount, 2),
        "spending_rows": spending_rows,
        "currency_rows": currency_rows,
        "budget_alert": budget_alert,
    }


# ============================================================
# JSON CLEANING
# ============================================================

def clean_json_response(text):
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    return text.strip()


# ============================================================
# RECEIPT ANALYSIS
#
# Apple Vision OCR = reads receipt text
# Gemma 3 4B = understands receipt context
# ============================================================

def analyze_receipt(image_bytes):

    vision_ocr_path = os.path.join(
        os.path.dirname(__file__),
        "vision_ocr"
    )

    if ollama is None or not os.path.exists(vision_ocr_path):
        raise RuntimeError(
            "Receipt scanning uses Apple Vision + local Gemma and runs in the "
            "local version of FinVault. In this live demo, add the transaction "
            "as text instead and the ML model will categorize it."
        )

    temp_path = None

    try:

        # ----------------------------------------------------
        # 1. SAVE IMAGE TEMPORARILY
        # ----------------------------------------------------

        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp_file:

            temp_file.write(image_bytes)
            temp_path = temp_file.name


        # ----------------------------------------------------
        # 2. APPLE VISION OCR
        # ----------------------------------------------------

        import time
        ocr_start = time.perf_counter()

        ocr_result = subprocess.run(
            [
                vision_ocr_path,
                temp_path
            ],
            capture_output=True,
            text=True,
            timeout=60
        )
        print(f"OCR time: {time.perf_counter() - ocr_start:.2f}s")


        if ocr_result.returncode != 0:

            raise RuntimeError(
                "Vision OCR failed: "
                + ocr_result.stderr.strip()
            )


        try:

            ocr_data = json.loads(
                ocr_result.stdout.strip()
            )

        except json.JSONDecodeError:

            raise RuntimeError(
                "Vision OCR returned invalid JSON."
            )


        if not ocr_data.get("success"):

            raise RuntimeError(
                ocr_data.get(
                    "error",
                    "Vision OCR failed."
                )
            )


        ocr_text = ocr_data.get(
            "text",
            ""
        )


        if not ocr_text.strip():

            raise ValueError(
                "No readable text was found on the receipt."
            )


        print("\n===== VISION OCR RESULT =====")

        print(
            "OCR text length :",
            len(ocr_text)
        )

        print(
            "OCR confidence  :",
            ocr_data.get("total_confidence")
        )


        # ----------------------------------------------------
        # 3. GEMMA INTERPRETS RECEIPT
        # ----------------------------------------------------

        categories = "\n".join(
            f"- {category}"
            for category in CATEGORIES
        )


        prompt = f"""
Extract receipt information from the OCR text.

Allowed categories:
{categories}

Rules:
- Identify the actual merchant, not its address or phone.
- Extract the printed date. Do not invent dates.
- Identify the final payable amount, not subtotal, tax,
  discount, savings, cash tender or change.
- Prefer AMOUNT DUE, AMT DUE, GRAND TOTAL, NET PAYABLE
  or FINAL TOTAL.
- If the payable amount is unclear, set confidence to Low.
- Categorize according to the purchased items.
- Include actual purchased products only. Exclude tax,
  fees, headings, modifiers and payment details.
- Never invent missing information.
- Use ISO currency codes such as USD or INR.

OCR TEXT:
{ocr_text}

Return only valid JSON:
{{
  "merchant": "",
  "date": "",
  "total_amount": 0.00,
  "currency": "",
  "total_label": "",
  "amount_confidence": "Low",
  "category": "Other",
  "items": []
}}
        """

        gemma_start = time.perf_counter()

        response = ollama.chat(
            model="gemma3:1b",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            format="json",
            options={
                "temperature": 0,
                "num_ctx": 2048,
                "num_predict": 400,
            },
            keep_alive="60s",
        )
        print(f"Gemma time: {time.perf_counter() - gemma_start:.2f}s")


        gemma_output = clean_json_response(
            response["message"]["content"]
        )


        try:

            gemma_data = json.loads(
                gemma_output
            )

        except json.JSONDecodeError:

            raise ValueError(
                "Gemma returned invalid JSON."
            )


        # ----------------------------------------------------
        # ----------------------------------------------------
        # 4. EXTRACT PAYABLE TOTAL FROM OCR

        import re

        receipt_lines = [
            line.strip()
            for line in ocr_text.splitlines()
            if line.strip()
        ]

        amount_pattern = re.compile(
            r"(?<![A-Za-z0-9/])(?:[$₹€£]\s*)?"
            r"(\d{1,3}(?:,\d{3})*|\d+)"
            r"(?:\.(\d{1,2}))?(?!\d)"
        )

        excluded_line = re.compile(
            r"\b(sub[\s-]?total|tax|gst|vat|discount|"
            r"savings?|cash|tender|change|chng|tip|"
            r"gratuity|service charge|void|refund|"
            r"received|credit card|debit card)\b",
            re.IGNORECASE
        )

        strong_labels = re.compile(
            r"\b(grand\s+total|total\s+due|amount\s+due|"
            r"amt\s+due|net\s+payable|amount\s+payable|"
            r"balance\s+due|final\s+total|net\s+total|"
            r"bill\s+total|payable)\b",
            re.IGNORECASE
        )

        candidates = []

        for index, line in enumerate(receipt_lines):

            if excluded_line.search(line):
                continue

            strong = strong_labels.search(line)
            plain = re.search(r"\btotal\b", line, re.IGNORECASE)
            compact = re.sub(r"[^A-Z]", "", line.upper())

            if strong:
                priority = 0
                label = strong.group(0)
                confidence = "High"
            elif plain:
                priority = 1
                label = plain.group(0)
                confidence = "High"
            elif compact in {"TOTL", "GRANDTOTL"}:
                priority = 2
                label = line
                confidence = "Medium"
            else:
                continue

            for offset in (0, 1, -1):

                pos = index + offset

                if not 0 <= pos < len(receipt_lines):
                    continue

                candidate_line = receipt_lines[pos]

                if excluded_line.search(candidate_line):
                    continue

                matches = list(amount_pattern.finditer(candidate_line))

                if offset == 0:
                    matches = [
                        m for m in matches
                        if m.start() >= (
                            strong.end() if strong
                            else plain.end() if plain
                            else 0
                        )
                    ]

                for match in matches:

                    whole = match.group(1).replace(",", "")
                    decimal = match.group(2)

                    value = float(
                        whole + ("." + decimal if decimal else "")
                    )

                    if value > 0:
                        candidates.append((
                            priority,
                            abs(offset),
                            -index,
                            value,
                            label,
                            confidence
                        ))

        if candidates:

            candidates.sort(key=lambda item: item[:3])

            (
                priority,
                distance,
                _,
                total_amount,
                total_label,
                amount_confidence
            ) = candidates[0]

            print(
                f"OCR payable total: {total_amount:.2f} "
                f"({total_label}, {amount_confidence})"
            )

        else:

            try:
                total_amount = float(gemma_data.get("total_amount"))
            except (TypeError, ValueError):
                total_amount = 0

            if total_amount <= 0:
                raise ValueError(
                    "Could not identify a reliable payable total."
                )

            total_label = gemma_data.get("total_label")
            amount_confidence = "Low"

            print("Using Gemma fallback: Low confidence.")

        # 5. FINAL RECEIPT OBJECT
        # ----------------------------------------------------

        receipt = {

            "merchant": gemma_data.get(
                "merchant"
            ),

            "date": gemma_data.get(
                "date"
            ),

            "total_amount": total_amount,

            "currency": gemma_data.get(
                "currency",
                "INR"
            ),

            "total_label": total_label,

            "amount_confidence": amount_confidence,

            "category": categorize_receipt(
                ocr_text=ocr_text,
                merchant=gemma_data.get("merchant", ""),
                items=gemma_data.get("items", []),
                suggested_category=gemma_data.get("category", "Other"),
            ),

            "items": gemma_data.get(
                "items",
                []
            ),

            "ocr_text": ocr_text,
        }


        print("\n===== RECEIPT AI RESULT =====")

        print(
            json.dumps(
                receipt,
                indent=2
            )
        )


        return receipt


    finally:

        if (
            temp_path
            and os.path.exists(temp_path)
        ):

            os.remove(
                temp_path
            )


# ============================================================
# HTML
# ============================================================

HTML = """
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>FinVault AI — Smart Personal Finance</title>
<meta name="description" content="AI-powered personal finance and digital receipt vault by Sanjana Reddy. Track expenses, auto-categorise transactions with ML, and see spending insights.">
<meta property="og:type" content="website">
<meta property="og:title" content="FinVault AI — Smart Personal Finance">
<meta property="og:description" content="AI-powered personal finance and digital receipt vault. Track expenses, auto-categorise transactions with ML, and see spending insights.">
<meta property="og:url" content="https://finvault-ai-h564.onrender.com/">
<meta property="og:image" content="https://finvault-ai-h564.onrender.com/preview.png">
<meta property="og:image:width" content="1280">
<meta property="og:image:height" content="640">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="FinVault AI — Smart Personal Finance">
<meta name="twitter:description" content="AI-powered personal finance and digital receipt vault by Sanjana Reddy.">
<meta name="twitter:image" content="https://finvault-ai-h564.onrender.com/preview.png">

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont,
                 "Segoe UI", Roboto, Arial, sans-serif;
    background: #f7f8fc;
    color: #202124;
}


/* ==========================================================
   SIDEBAR
   ========================================================== */

.sidebar {
    position: fixed;
    left: 0;
    top: 0;
    bottom: 0;
    width: 230px;
    background: white;
    border-right: 1px solid #e7e9ef;
    padding: 25px 16px;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    padding: 0 12px 30px;
}

.brand span {
    color: #5b5ce2;
}

.nav {
    display: flex;
    flex-direction: column;
    gap: 6px;
}

.nav a {
    text-decoration: none;
    color: #606775;
    padding: 12px 14px;
    border-radius: 10px;
    font-size: 15px;
    font-weight: 600;
}

.nav a:hover,
.nav a.active {
    background: #eef0ff;
    color: #4f46e5;
}

.sidebar-section {
    margin-top: 34px;
    padding: 0 12px;
}

.sidebar-label {
    font-size: 11px;
    color: #9aa0ad;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 12px;
}

.filter-box {
    background: #f7f8fc;
    padding: 12px;
    border-radius: 12px;
    font-size: 13px;
    color: #6b7280;
}


/* ==========================================================
   MAIN
   ========================================================== */

.main {
    margin-left: 230px;
    min-height: 100vh;
}

.topbar {
    height: 74px;
    background: white;
    border-bottom: 1px solid #e7e9ef;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 32px;
}

.page-title {
    font-size: 22px;
    font-weight: 750;
}

.topbar-right {
    display: flex;
    align-items: center;
    gap: 12px;
}

.ai-badge {
    background: #eef0ff;
    color: #4f46e5;
    padding: 8px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}

.content {
    padding: 30px;
}


/* ==========================================================
   TOOLBAR
   ========================================================== */

.toolbar {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 18px;
}

.search {
    flex: 1;
    min-width: 260px;
    border: 1px solid #dddfea;
    background: white;
    padding: 11px 14px;
    border-radius: 10px;
    outline: none;
    font-size: 14px;
}

.filter {
    border: 1px solid #dddfea;
    background: white;
    padding: 11px 14px;
    border-radius: 10px;
    color: #555b69;
    font-size: 14px;
}


/* ==========================================================
   MESSAGES
   ========================================================== */

.warning {
    background: #fff7ed;
    border: 1px solid #fed7aa;
    color: #c2410c;
    padding: 12px 15px;
    border-radius: 10px;
    margin-bottom: 18px;
    font-weight: 600;
    display: inline-block;
}

.error {
    background: #fef2f2;
    border: 1px solid #fecaca;
    color: #b91c1c;
    padding: 12px 15px;
    border-radius: 10px;
    margin-bottom: 18px;
    font-weight: 600;
}


/* ==========================================================
   BUTTONS
   ========================================================== */

.quick-actions {
    display: flex;
    gap: 10px;
    margin-bottom: 20px;
}

.btn {
    border: none;
    background: #5b5ce2;
    color: white;
    padding: 11px 15px;
    border-radius: 9px;
    font-weight: 700;
    cursor: pointer;
    text-decoration: none;
}

.btn-secondary {
    background: white;
    color: #4f46e5;
    border: 1px solid #dfe2f0;
}


/* ==========================================================
   TABLE
   ========================================================== */

.card {
    background: white;
    border: 1px solid #e8eaf0;
    border-radius: 14px;
    overflow: hidden;
}

.table-wrap {
    overflow-x: auto;
}

table {
    width: 100%;
    border-collapse: collapse;
    min-width: 760px;
}

th {
    background: #fafbfc;
    color: #727887;
    font-size: 12px;
    font-weight: 700;
    text-align: left;
    padding: 14px 16px;
    border-bottom: 1px solid #eceef3;
}

td {
    padding: 15px 16px;
    border-bottom: 1px solid #f0f1f4;
    font-size: 14px;
}

tbody tr:hover {
    background: #fbfbfe;
}

.merchant {
    font-weight: 650;
}

.subtext {
    color: #9096a3;
    font-size: 12px;
    margin-top: 3px;
}

.amount {
    font-weight: 700;
}

.pill {
    display: inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    background: #eef0ff;
    color: #4f46e5;
    font-size: 12px;
    font-weight: 700;
}

.empty {
    text-align: center;
    padding: 60px 20px;
    color: #9096a3;
}


/* ==========================================================
   MODALS
   ========================================================== */

.modal-bg {
    position: fixed;
    inset: 0;
    background: rgba(20, 22, 35, 0.45);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
    z-index: 1000;
}

.modal {
    background: white;
    max-width: 650px;
    width: 100%;
    border-radius: 18px;
    padding: 26px;
}

.modal textarea {
    width: 100%;
    min-height: 130px;
    border: 1px solid #dfe2eb;
    border-radius: 10px;
    padding: 12px;
    font-family: inherit;
    resize: vertical;
}

.receipt-dropzone {
    border: 2px dashed #c9ccef;
    background: #f8f9ff;
    border-radius: 14px;
    padding: 28px 18px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s ease, background 0.2s ease,
                transform 0.2s ease;
    outline: none;
}

.receipt-dropzone:hover,
.receipt-dropzone:focus-visible,
.receipt-dropzone.drag-over {
    border-color: #5b5ce2;
    background: #f0f1ff;
}

.receipt-dropzone.drag-over {
    transform: scale(1.01);
}

.dropzone-icon {
    width: 48px;
    height: 48px;
    margin: 0 auto 12px;
    border-radius: 14px;
    display: grid;
    place-items: center;
    background: #e9eaff;
    color: #4f46e5;
    font-size: 24px;
}

.dropzone-title {
    margin: 0 0 6px;
    color: #25283a;
    font-weight: 750;
    font-size: 15px;
}

.dropzone-hint {
    margin: 0;
    color: #73798a;
    font-size: 12px;
}

.browse-files-btn {
    margin-top: 14px;
    border: 1px solid #dfe2f0;
    background: white;
    color: #4f46e5;
    padding: 9px 13px;
    border-radius: 9px;
    font-weight: 700;
    cursor: pointer;
}

.browse-files-btn:hover {
    background: #f5f5ff;
}

.receipt-file-input {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
}

.receipt-preview-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(125px, 1fr));
    gap: 12px;
    margin-top: 15px;
}

.receipt-preview-card {
    min-width: 0;
    border: 1px solid #e7e9f1;
    background: #fff;
    border-radius: 11px;
    padding: 8px;
    position: relative;
}

.receipt-preview-card img {
    display: block;
    width: 100%;
    height: 105px;
    object-fit: cover;
    border-radius: 7px;
    background: #f1f2f7;
}

.receipt-preview-name {
    display: block;
    margin-top: 7px;
    color: #555b69;
    font-size: 11px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.remove-receipt-btn {
    position: absolute;
    top: 13px;
    right: 13px;
    width: 25px;
    height: 25px;
    border: 0;
    border-radius: 50%;
    background: rgba(31, 35, 50, 0.82);
    color: white;
    font-size: 17px;
    line-height: 1;
    cursor: pointer;
}

.receipt-selection-status {
    min-height: 18px;
    margin: 9px 2px 0;
    color: #687083;
    font-size: 12px;
}

.receipt-form-actions {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 18px;
}

.receipt-form-actions .btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
}

.close {
    float: right;
    cursor: pointer;
    color: #7a7f8c;
    font-size: 20px;
}


/* ==========================================================
   INSIGHTS, BUDGET AND ALERTS
   ========================================================== */
.insights-section { margin: 4px 0 26px; }
.insights-heading { display:flex; align-items:flex-end; justify-content:space-between; gap:12px; margin-bottom:14px; }
.insights-heading h2 { margin:0; font-size:19px; }
.insights-heading p { margin:5px 0 0; color:#89909d; font-size:12px; }
.insights-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin-bottom:14px; }
.insight-card { background:#fff; border:1px solid #e8eaf0; border-radius:13px; padding:17px; min-width:0; }
.insight-label { color:#7b8290; font-size:12px; font-weight:650; }
.insight-value { margin-top:8px; font-size:23px; font-weight:800; color:#22253a; overflow-wrap:anywhere; }
.insight-note { margin-top:5px; color:#9298a5; font-size:11px; }
.insights-columns { display:grid; grid-template-columns:minmax(0,1.2fr) minmax(280px,0.8fr); gap:14px; align-items:stretch; }
.insight-panel { background:#fff; border:1px solid #e8eaf0; border-radius:13px; padding:18px; min-width:0; }
.insight-panel h3 { margin:0 0 5px; font-size:15px; }
.panel-hint { margin:0 0 14px; color:#9096a3; font-size:11px; }
.spending-row { margin:13px 0; }
.spending-row-top { display:flex; justify-content:space-between; gap:10px; font-size:12px; margin-bottom:6px; }
.spending-track { height:8px; overflow:hidden; border-radius:99px; background:#eef0f7; }
.spending-bar { height:100%; border-radius:99px; background:#6867e8; }
.budget-alert { padding:10px 12px; margin:12px 0; border-radius:9px; background:#fff7ed; color:#b45309; font-size:12px; font-weight:700; border:1px solid #fed7aa; }
.budget-form { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
.budget-form input,.budget-form select { min-width:0; flex:1; border:1px solid #dfe2eb; border-radius:8px; padding:10px; background:white; }
.budget-progress { height:10px; background:#eef0f7; border-radius:99px; overflow:hidden; margin:10px 0 6px; }
.budget-progress-fill { height:100%; background:#6867e8; border-radius:99px; }
.currency-note { color:#9298a5; font-size:11px; margin-top:10px; }
.alert-list { display:flex; flex-direction:column; gap:9px; max-height:280px; overflow:auto; }
.alert-item { border:1px solid #f1e3ce; border-left:4px solid #d97706; border-radius:9px; padding:10px 11px; background:#fffdfa; }
.alert-item.high { border-color:#fecaca; border-left-color:#dc2626; background:#fffafa; }
.alert-item strong { display:block; font-size:12px; }
.alert-item p { margin:5px 0 0; color:#6f7684; font-size:11px; line-height:1.45; }
.alert-meta { margin-top:5px; color:#9aa0ad; font-size:10px; }
.no-alerts { padding:16px; background:#f7f8fc; border-radius:9px; color:#747b89; font-size:12px; }
.risk-pill { background:#fff1e6; color:#b45309; }
.risk-pill.high { background:#fef2f2; color:#b91c1c; }
@media (max-width:1100px) { .insights-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media (max-width:850px) { .insights-columns { grid-template-columns:1fr; } }
@media (max-width:560px) { .insights-grid { grid-template-columns:1fr; } }


/* ==========================================================
   RESPONSIVE
   ========================================================== */

@media (max-width: 850px) {

    .sidebar {
        width: 76px;
    }

    .brand {
        font-size: 18px;
        padding-left: 10px;
    }

    .nav a {
        font-size: 0;
        text-align: center;
    }

    .nav a::first-letter {
        font-size: 18px;
    }

    .main {
        margin-left: 76px;
    }

    .sidebar-section {
        display: none;
    }
}

</style>

</head>


<body>


<!-- =======================================================
     SIDEBAR
     ======================================================= -->

<aside class="sidebar">

    <div class="brand">
        Fin<span>Vault</span>
    </div>

    <nav class="nav">

        <a href="/" class="active">
            Transactions
        </a>

        <a href="#insights">
            Dashboard
        </a>

        <a href="#">
            Categories
        </a>

        <a href="#">
            Reports
        </a>

        <a href="#">
            Settings
        </a>

    </nav>


    <div class="sidebar-section">

        <div class="sidebar-label">
            Quick Filters
        </div>

        <div class="filter-box">
            Date range<br>
            All time

            <br><br>

            Account<br>
            All accounts
        </div>

    </div>

</aside>


<!-- =======================================================
     MAIN
     ======================================================= -->

<main class="main">

    <header class="topbar">

        <div class="page-title">
            Transactions
        </div>

        <div class="topbar-right">

            <div class="ai-badge">
                Gemma 3 4B · Local AI
            </div>

            <button
                class="btn btn-secondary"
                type="button"
                onclick="openTransactionModal()"
            >
                + Add Transaction
            </button>

            <button
                class="btn"
                type="button"
                onclick="openReceiptModal()"
            >
                + Receipt
            </button>

        </div>

    </header>


    <section class="content">


        {% if error %}

            <div class="error">
                {{ error }}
            </div>

        {% endif %}


        {% if batch_message %}

            <div class="warning">
                {{ batch_message }}
            </div>

        {% endif %}


        <!-- SPENDING INSIGHTS, BUDGET MONITOR AND RISK ALERTS -->
        <section class="insights-section" id="insights">
            <div class="insights-heading">
                <div>
                    <h2>Spending Insights</h2>
                    <p>Current-month activity · amounts remain grouped by currency</p>
                </div>
            </div>

            <div class="insights-grid">
                <div class="insight-card">
                    <div class="insight-label">Monthly spend · {{ budget_currency }}</div>
                    <div class="insight-value">{{ "{:,.2f}".format(monthly_spend) }}</div>
                    <div class="insight-note">Debits recorded this month</div>
                </div>
                <div class="insight-card">
                    <div class="insight-label">Transactions this month</div>
                    <div class="insight-value">{{ month_count }}</div>
                    <div class="insight-note">Includes debit and credit records</div>
                </div>
                <div class="insight-card">
                    <div class="insight-label">Top spending category</div>
                    <div class="insight-value" style="font-size:19px;">{{ top_category }}</div>
                    <div class="insight-note">{{ "{:,.2f}".format(top_category_amount) }} {{ budget_currency }}</div>
                </div>
                <div class="insight-card">
                    <div class="insight-label">Needs review / alerts</div>
                    <div class="insight-value">{{ flagged_count }}</div>
                    <div class="insight-note">Potentially unusual or needs review</div>
                </div>
            </div>

            <div class="insights-columns">
                <div class="insight-panel">
                    <h3>Spending by category</h3>
                    <p class="panel-hint">{{ budget_currency }} expenses this month</p>
                    {% if spending_rows %}
                        {% for row in spending_rows %}
                            <div class="spending-row">
                                <div class="spending-row-top">
                                    <span>{{ row.category }}</span>
                                    <strong>{{ "{:,.2f}".format(row.amount) }} · {{ row.percent }}%</strong>
                                </div>
                                <div class="spending-track"><div class="spending-bar" style="width: {{ row.bar_width }}%;"></div></div>
                            </div>
                        {% endfor %}
                    {% else %}
                        <div class="no-alerts">No expense data for {{ budget_currency }} this month yet.</div>
                    {% endif %}
                    {% if currency_rows %}
                        <div class="currency-note">
                            Monthly totals by currency: {% for row in currency_rows %}{{ row.currency }} {{ "{:,.2f}".format(row.amount) }}{% if not loop.last %} · {% endif %}{% endfor %}
                        </div>
                    {% endif %}
                </div>

                <div class="insight-panel">
                    <h3>Monthly budget</h3>
                    <p class="panel-hint">Set a limit to activate budget notifications.</p>
                    {% if monthly_budget > 0 %}
                        <div class="insight-value" style="font-size:22px;">{{ "{:,.2f}".format(monthly_spend) }} / {{ "{:,.2f}".format(monthly_budget) }} {{ budget_currency }}</div>
                        <div class="budget-progress"><div class="budget-progress-fill" style="width: {{ budget_progress }}%;"></div></div>
                        <div class="currency-note">{{ budget_percent }}% used{% if budget_remaining >= 0 %} · {{ "{:,.2f}".format(budget_remaining) }} {{ budget_currency }} remaining{% else %} · {{ "{:,.2f}".format(-budget_remaining) }} {{ budget_currency }} over budget{% endif %}</div>
                    {% else %}
                        <div class="no-alerts">No monthly budget set yet. Add one below to receive 80% and 100% alerts.</div>
                    {% endif %}
                    {% if budget_alert %}<div class="budget-alert">⚠ {{ budget_alert }}</div>{% endif %}
                    <form method="POST" class="budget-form">
                        <input type="hidden" name="action" value="budget">
                        <input type="number" name="monthly_budget" min="1" step="0.01" placeholder="Monthly limit" value="{{ monthly_budget if monthly_budget > 0 else '' }}" required aria-label="Monthly budget amount">
                        <select name="budget_currency" aria-label="Budget currency">
                            {% for currency in currencies %}
                                <option value="{{ currency }}" {% if currency == budget_currency %}selected{% endif %}>{{ currency }}</option>
                            {% endfor %}
                        </select>
                        <button class="btn" type="submit">Save budget</button>
                    </form>
                </div>
            </div>

            <div class="insight-panel" style="margin-top:14px;">
                <h3>Security alerts</h3>
                <p class="panel-hint">Rule-based signals for review only — an alert does not confirm fraud.</p>
                {% if recent_alerts %}
                    <div class="alert-list">
                        {% for alert in recent_alerts %}
                            <div class="alert-item {% if alert.risk_level == 'High' %}high{% endif %}">
                                <strong>{{ alert.merchant or 'Unknown merchant' }} · {{ alert.currency }} {{ "{:,.2f}".format(alert.amount or 0) }}</strong>
                                {% for reason in alert.risk_reasons %}<p>{{ reason }}</p>{% endfor %}
                                <div class="alert-meta">{{ alert.created_at }} · {{ alert.risk_level }} priority</div>
                            </div>
                        {% endfor %}
                    </div>
                {% else %}
                    <div class="no-alerts">No unusual transaction patterns detected in the available history.</div>
                {% endif %}
            </div>
        </section>


        <!-- SEARCH / FILTERS -->

        <div class="toolbar">

            <input
                id="search"
                class="search"
                type="text"
                placeholder="Search merchant or description..."
                onkeyup="filterTable()"
            >

            <select
                id="categoryFilter"
                class="filter"
                onchange="filterTable()"
            >

                <option value="">
                    All categories
                </option>

                {% for category in categories %}

                    <option value="{{ category }}">
                        {{ category }}
                    </option>

                {% endfor %}

            </select>


            <select class="filter">

                <option>
                    All dates
                </option>

                <option>
                    Today
                </option>

                <option>
                    This week
                </option>

                <option>
                    This month
                </option>

            </select>


            <select class="filter">

                <option>
                    All accounts
                </option>

            </select>

        </div>


        {% if review_count > 0 %}

            <div class="warning">

                ⚠ {{ review_count }}
                transaction(s) need review

            </div>

        {% endif %}


        <!-- SELECT / DELETE -->

        <form
            method="POST"
            action="/delete-transactions"
            id="deleteForm"
        >

            <div class="quick-actions">

                <button
                    type="button"
                    class="btn btn-secondary"
                    onclick="selectAllTransactions()"
                >
                    Select all
                </button>

                <button
                    type="submit"
                    class="btn"
                    onclick="return confirmDeleteSelected()"
                >
                    Delete selected
                </button>

            </div>


            <!-- TRANSACTION TABLE -->

            <div class="card">

                {% if transactions %}

                    <div class="table-wrap">

                        <table id="transactionTable">

                            <thead>

                                <tr>

                                    <th>

                                        <input
                                            type="checkbox"
                                            id="selectAll"
                                            onclick="toggleAllTransactions()"
                                        >

                                    </th>

                                    <th>
                                        Date
                                    </th>

                                    <th>
                                        Merchant / Description
                                    </th>

                                    <th>
                                        Amount
                                    </th>

                                    <th>
                                        Category
                                    </th>

                                    <th>
                                        Review status
                                    </th>

                                </tr>

                            </thead>


                            <tbody>

                                {% for t in transactions %}

                                    <tr>

                                        <td>

                                            <input
                                                type="checkbox"
                                                name="transaction_ids"
                                                value="{{ t['id'] }}"
                                                class="transaction-checkbox"
                                            >

                                        </td>


                                        <td>
                                            {{ t["created_at"][:10] }}
                                        </td>


                                        <td>

                                            <div class="merchant">
                                                {{ t["merchant"] or "Unknown Merchant" }}
                                            </div>

                                            <div class="subtext">
                                                {{ t["raw_text"] }}
                                            </div>

                                        </td>


                                        <td class="amount">

                                            {% if t["amount"] is not none %}

                                                {{ t["currency"] }}
                                                {{ "{:,.2f}".format(t["amount"]) }}

                                            {% else %}

                                                {{ t["currency"] }} -

                                            {% endif %}

                                        </td>


                                        <td>
                                            <span class="pill">{{ t["category"] }}</span>
                                        </td>

                                        <td>
                                            {% if t["risk_reasons"] %}
                                                <span class="pill risk-pill {% if t["risk_level"] == 'High' %}high{% endif %}">Potentially suspicious</span>
                                                <div class="subtext">{{ t["risk_reasons"]|join('; ') }}</div>
                                            {% elif t["status"] == "Needs Review" %}
                                                <span class="pill risk-pill">Needs review</span>
                                            {% else %}
                                                <span class="pill">{{ t["status"] or "Recorded" }}</span>
                                            {% endif %}
                                        </td>

                                    </tr>

                                {% endfor %}

                            </tbody>

                        </table>

                    </div>

                {% else %}

                    <div class="empty">

                        No transactions yet.

                        <br><br>

                        Analyze a transaction or receipt
                        to create your first record.

                    </div>

                {% endif %}

            </div>

        </form>


    </section>

</main>


<!-- =======================================================
     TRANSACTION MODAL
     ======================================================= -->

<div
    id="transactionModal"
    class="modal-bg"
>

    <div class="modal">

        <span
            class="close"
            onclick="closeTransactionModal()"
        >
            ×
        </span>

        <h2>
            Analyze Transaction
        </h2>

        <form method="POST">

            <input
                type="hidden"
                name="action"
                value="transaction"
            >

            <textarea
                name="transaction"
                placeholder="Example: 450 at stationary"
                required
            ></textarea>

            <br><br>

            <button
                class="btn"
                type="submit"
            >
                Analyze with AI
            </button>

        </form>

    </div>

</div>


<!-- =======================================================
     RECEIPT MODAL
     ======================================================= -->

<div
    id="receiptModal"
    class="modal-bg"
>

    <div class="modal">

        <span
            class="close"
            onclick="closeReceiptModal()"
        >
            ×
        </span>

        <h2>
            Analyze Receipt(s)
        </h2>

        <p style="color:#6b7280; font-size:13px;">
            Select one or multiple receipt images.
        </p>

        <form
            method="POST"
            enctype="multipart/form-data"
            id="receiptForm"
        >

            <input
                type="hidden"
                name="action"
                value="receipt"
            >

            <input
                id="receiptFiles"
                class="receipt-file-input"
                type="file"
                name="receipts"
                accept="image/*"
                multiple
                tabindex="-1"
            >

            <div
                id="receiptDropzone"
                class="receipt-dropzone"
                role="button"
                tabindex="0"
                aria-label="Choose receipt images or drag and drop them here"
            >
                <div class="dropzone-icon" aria-hidden="true">↑</div>
                <p class="dropzone-title">Drag &amp; drop your receipts here</p>
                <p class="dropzone-hint">JPG, PNG, WEBP · Browse files, drag from Finder, or copy an image and press ⌘V / Ctrl+V</p>
                <button
                    class="browse-files-btn"
                    id="browseReceiptsBtn"
                    type="button"
                >
                    Browse files
                </button>
                <button
                    class="browse-files-btn"
                    id="pasteReceiptsBtn"
                    type="button"
                >
                    Paste image (then press ⌘V / Ctrl+V)
                </button>
            </div>

            <div
                id="receiptSelectionStatus"
                class="receipt-selection-status"
                aria-live="polite"
            >No files selected.</div>

            <div
                id="receiptPreviewGrid"
                class="receipt-preview-grid"
                aria-label="Selected receipt previews"
            ></div>

            <div class="receipt-form-actions">
                <button
                    class="btn"
                    id="processReceiptsBtn"
                    type="submit"
                    disabled
                >
                    Process Receipt(s)
                </button>
            </div>

        </form>

    </div>

</div>


<script>


/* ==========================================================
   RECEIPT UPLOAD: BROWSE, DRAG/DROP, CLIPBOARD PASTE + PREVIEW
   ========================================================== */

const receiptInput = document.getElementById("receiptFiles");
const receiptModal = document.getElementById("receiptModal");
const receiptDropzone = document.getElementById("receiptDropzone");
const receiptPreviewGrid = document.getElementById("receiptPreviewGrid");
const receiptSelectionStatus = document.getElementById("receiptSelectionStatus");
const processReceiptsBtn = document.getElementById("processReceiptsBtn");
const receiptForm = document.getElementById("receiptForm");
const browseReceiptsBtn = document.getElementById("browseReceiptsBtn");
const pasteReceiptsBtn = document.getElementById("pasteReceiptsBtn");

let selectedReceiptFiles = [];
let previewObjectUrls = [];

function isReceiptModalOpen() {
    return receiptModal && window.getComputedStyle(receiptModal).display !== "none";
}

function updateReceiptStatus(message) {
    receiptSelectionStatus.textContent = message;
}

function syncReceiptInput() {
    // The Flask route receives request.files.getlist("receipts"), so keep
    // the actual form input synchronized with files from all three sources.
    if (typeof DataTransfer === "undefined") {
        throw new Error("This browser cannot combine selected files. Please use Browse files.");
    }
    const transfer = new DataTransfer();
    selectedReceiptFiles.forEach(function(file) {
        transfer.items.add(file);
    });
    receiptInput.files = transfer.files;
    if (receiptInput.files.length !== selectedReceiptFiles.length) {
        throw new Error("The browser could not attach the selected images to the upload form. Please try Browse files.");
    }
}

function renderReceiptPreviews() {
    previewObjectUrls.forEach(function(url) {
        URL.revokeObjectURL(url);
    });
    previewObjectUrls = [];
    receiptPreviewGrid.replaceChildren();

    selectedReceiptFiles.forEach(function(file, index) {
        const card = document.createElement("div");
        card.className = "receipt-preview-card";

        const preview = document.createElement("img");
        const objectUrl = URL.createObjectURL(file);
        previewObjectUrls.push(objectUrl);
        preview.src = objectUrl;
        preview.alt = "Preview of " + file.name;

        const fileName = document.createElement("span");
        fileName.className = "receipt-preview-name";
        fileName.textContent = file.name;
        fileName.title = file.name;

        const removeButton = document.createElement("button");
        removeButton.className = "remove-receipt-btn";
        removeButton.type = "button";
        removeButton.textContent = "×";
        removeButton.setAttribute("aria-label", "Remove " + file.name);
        removeButton.addEventListener("click", function() {
            selectedReceiptFiles.splice(index, 1);
            try {
                syncReceiptInput();
                renderReceiptPreviews();
            } catch (error) {
                updateReceiptStatus(error.message);
            }
        });

        card.appendChild(preview);
        card.appendChild(fileName);
        card.appendChild(removeButton);
        receiptPreviewGrid.appendChild(card);
    });

    const count = selectedReceiptFiles.length;
    if (count === 0) {
        updateReceiptStatus("No files selected. Browse, drag files here, or paste an image.");
    } else {
        updateReceiptStatus(count + (count === 1
            ? " receipt image ready to process."
            : " receipt images ready to process."));
    }
    processReceiptsBtn.disabled = count === 0;
}

function isReceiptImageFile(file) {
    if (!file) return false;
    const mime = (file.type || "").toLowerCase();
    if (mime.startsWith("image/")) return true;

    // Finder/Safari may provide an empty or generic MIME type for dragged files.
    // Fall back to the filename extension so valid receipt photos are accepted.
    const name = (file.name || "").toLowerCase();
    return /\\.(jpe?g|png|webp|heic|heif|tif?f|bmp)$/i.test(name);
}

function addReceiptFiles(fileList, sourceLabel) {
    const incomingFiles = Array.from(fileList || []);
    const imageFiles = incomingFiles.filter(isReceiptImageFile);
    const rejectedCount = incomingFiles.length - imageFiles.length;
    let addedCount = 0;

    imageFiles.forEach(function(file) {
        const alreadyAdded = selectedReceiptFiles.some(function(existing) {
            return existing.name === file.name &&
                   existing.size === file.size &&
                   existing.type === file.type &&
                   existing.lastModified === file.lastModified;
        });
        if (!alreadyAdded) {
            selectedReceiptFiles.push(file);
            addedCount += 1;
        }
    });

    try {
        syncReceiptInput();
        renderReceiptPreviews();
        if (rejectedCount > 0) {
            updateReceiptStatus(rejectedCount + " non-image file(s) skipped. " +
                selectedReceiptFiles.length + " receipt image(s) ready.");
        } else if (imageFiles.length === 0) {
            updateReceiptStatus("No image was detected. Use an image file, or copy the image itself before pressing Cmd+V / Ctrl+V.");
        } else if (addedCount === 0) {
            updateReceiptStatus("Those image(s) are already in the selection.");
        } else if (sourceLabel) {
            updateReceiptStatus(addedCount + (addedCount === 1 ? " image added from " : " images added from ") +
                sourceLabel + ". " + selectedReceiptFiles.length + " receipt image(s) ready.");
        }
    } catch (error) {
        updateReceiptStatus(error.message);
    }
}

// Browse from the file picker.
receiptDropzone.addEventListener("click", function(event) {
    if (event.target !== browseReceiptsBtn && event.target !== pasteReceiptsBtn) {
        receiptInput.click();
    }
});

receiptDropzone.addEventListener("keydown", function(event) {
    if (event.target === receiptDropzone && (event.key === "Enter" || event.key === " ")) {
        event.preventDefault();
        receiptInput.click();
    }
});

browseReceiptsBtn.addEventListener("click", function(event) {
    event.preventDefault();
    event.stopPropagation();
    receiptInput.click();
});

receiptInput.addEventListener("change", function() {
    addReceiptFiles(receiptInput.files, "Browse files");
});

// A dedicated paste prompt gives the page focus before the user presses Cmd+V.
pasteReceiptsBtn.addEventListener("click", function(event) {
    event.preventDefault();
    event.stopPropagation();
    receiptDropzone.focus();
    updateReceiptStatus("Ready to paste. Now press Cmd+V on Mac or Ctrl+V on Windows after copying the image itself.");
});

// Robust file drag handling for Safari and Chromium on macOS.
// While the receipt modal is open, prevent the browser's default navigation
// for every drop on the page. This stops Safari from opening data:image URLs
// in a new tab when it fails to expose the drag as a File immediately.
function extractReceiptFiles(dataTransfer) {
    if (!dataTransfer) return [];

    const files = Array.from(dataTransfer.files || []);
    Array.from(dataTransfer.items || []).forEach(function(item) {
        if (item.kind !== "file" || typeof item.getAsFile !== "function") return;
        const file = item.getAsFile();
        if (file) files.push(file);
    });

    const unique = [];
    const seen = new Set();
    files.forEach(function(file) {
        const key = [file.name || "", file.size || 0, file.type || "",
                     file.lastModified || 0].join("|");
        if (!seen.has(key)) {
            seen.add(key);
            unique.push(file);
        }
    });
    return unique;
}

function getDraggedDataImage(dataTransfer) {
    if (!dataTransfer || typeof dataTransfer.getData !== "function") return null;

    const values = [];
    ["text/uri-list", "text/plain", "text/html"].forEach(function(type) {
        try {
            const value = dataTransfer.getData(type);
            if (value) values.push(value);
        } catch (error) {
            // Safari may reject a data type that was not offered.
        }
    });

    for (const value of values) {
        const directMatch = value.match(/data:image\\/(?:png|jpe?g|webp|gif);base64,[a-z0-9+/=\\r\\n]+/i);
        if (directMatch) return directMatch[0].replace(/\\s/g, "");

        // Some browsers put the dragged image inside an HTML fragment.
        const htmlMatch = value.match(/<img\b[^>]*\bsrc=["'](data:image\\/(?:png|jpe?g|webp|gif);base64,[^"']+)["']/i);
        if (htmlMatch) return htmlMatch[1].replace(/\\s/g, "");
    }
    return null;
}

async function dataImageToFile(dataUrl) {
    const response = await fetch(dataUrl);
    const blob = await response.blob();
    const subtype = (blob.type.split("/")[1] || "png").toLowerCase().split("+")[0];
    const extension = subtype === "jpeg" ? "jpg" : subtype;
    return new File(
        [blob],
        "dragged-receipt-" + Date.now() + "." + extension,
        { type: blob.type || "image/png", lastModified: Date.now() }
    );
}

function setDropzoneHighlight(active) {
    if (receiptDropzone) receiptDropzone.classList.toggle("drag-over", active);
}

["dragenter", "dragover"].forEach(function(eventName) {
    // Window capture is intentional: prevent Safari from navigating away
    // before the event reaches the receipt drop zone.
    window.addEventListener(eventName, function(event) {
        if (!isReceiptModalOpen()) return;
        event.preventDefault();
        if (event.stopPropagation) event.stopPropagation();
        if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
        setDropzoneHighlight(true);
    }, true);
});

window.addEventListener("dragleave", function(event) {
    if (!isReceiptModalOpen()) return;
    const bounds = receiptDropzone.getBoundingClientRect();
    const insideDropzone = event.clientX >= bounds.left &&
        event.clientX <= bounds.right &&
        event.clientY >= bounds.top &&
        event.clientY <= bounds.bottom;
    if (!insideDropzone) setDropzoneHighlight(false);
}, true);

window.addEventListener("drop", async function(event) {
    if (!isReceiptModalOpen()) return;

    // Always stop the browser's default image/tab navigation while the
    // receipt modal is open, even if Safari exposes no File object.
    event.preventDefault();
    if (event.stopPropagation) event.stopPropagation();
    setDropzoneHighlight(false);

    const droppedFiles = extractReceiptFiles(event.dataTransfer);
    if (droppedFiles.length > 0) {
        addReceiptFiles(droppedFiles, "drag and drop");
        return;
    }

    // Safari sometimes exposes a dragged image as a data:image URL instead
    // of a File. Convert that payload to a File so the normal Flask form works.
    const dataImage = getDraggedDataImage(event.dataTransfer);
    if (dataImage) {
        try {
            const imageFile = await dataImageToFile(dataImage);
            addReceiptFiles([imageFile], "dragged image");
        } catch (error) {
            updateReceiptStatus("The dragged image could not be read. Please use Browse files or paste the image.");
        }
        return;
    }

    updateReceiptStatus(
        "Safari did not expose this drop as an image file. Drag the original JPG/PNG from Finder into the dashed area, or use Browse files."
    );
}, true);

// Paste image data from screenshots, Preview, Photos, or a copied image.
// Note: copying a file in Finder copies a file reference, not image bytes;
// for that workflow use Browse files or drag the file into this modal.
document.addEventListener("paste", function(event) {
    if (!isReceiptModalOpen()) return;

    const clipboard = event.clipboardData;
    if (!clipboard) return;

    const candidates = [];
    Array.from(clipboard.files || []).forEach(function(file) {
        if (file && file.type && file.type.toLowerCase().startsWith("image/")) {
            candidates.push(file);
        }
    });

    Array.from(clipboard.items || []).forEach(function(item) {
        if (item.kind !== "file" || !item.type || !item.type.toLowerCase().startsWith("image/")) {
            return;
        }
        const file = item.getAsFile();
        if (file) candidates.push(file);
    });

    // De-duplicate the same clipboard image exposed through both files and items.
    const unique = [];
    const seen = new Set();
    candidates.forEach(function(blob, index) {
        const key = [blob.type, blob.size, blob.name || "", blob.lastModified || 0].join("|");
        if (seen.has(key)) return;
        seen.add(key);
        let file = blob;
        if (!(blob instanceof File)) {
            const subtype = (blob.type || "image/png").split("/")[1] || "png";
            const ext = subtype === "jpeg" ? "jpg" : subtype.split("+")[0];
            file = new File([blob], "pasted-receipt-" + Date.now() + "-" + index + "." + ext,
                { type: blob.type || "image/png", lastModified: Date.now() });
        } else if (!blob.name) {
            file = new File([blob], "pasted-receipt-" + Date.now() + "-" + index + ".png",
                { type: blob.type || "image/png", lastModified: Date.now() });
        }
        unique.push(file);
    });

    if (unique.length === 0) {
        updateReceiptStatus("No image data found in clipboard. Copy the image itself (not just its filename), then press Cmd+V / Ctrl+V.");
        return;
    }

    event.preventDefault();
    addReceiptFiles(unique, "clipboard paste");
});

receiptForm.addEventListener("submit", function(event) {
    try {
        syncReceiptInput();
    } catch (error) {
        event.preventDefault();
        updateReceiptStatus(error.message);
        return;
    }
    if (selectedReceiptFiles.length === 0 || receiptInput.files.length === 0) {
        event.preventDefault();
        updateReceiptStatus("Please add at least one receipt image before processing.");
        return;
    }
    processReceiptsBtn.disabled = true;
    processReceiptsBtn.textContent = "Processing...";
});


/* ==========================================================
   MODALS
   ========================================================== */

function openTransactionModal() {

    document.getElementById(
        "transactionModal"
    ).style.display = "flex";

}

function closeTransactionModal() {

    document.getElementById(
        "transactionModal"
    ).style.display = "none";

}

function openReceiptModal() {

    document.getElementById(
        "receiptModal"
    ).style.display = "flex";

    // Keep keyboard paste available immediately after opening the modal.
    requestAnimationFrame(function() {
        const dropzone = document.getElementById("receiptDropzone");
        if (dropzone) dropzone.focus();
    });

}

function closeReceiptModal() {

    document.getElementById(
        "receiptModal"
    ).style.display = "none";

}


/* ==========================================================
   SEARCH + CATEGORY FILTER
   ========================================================== */

function filterTable() {

    const search =
        document.getElementById(
            "search"
        ).value.toLowerCase();

    const category =
        document.getElementById(
            "categoryFilter"
        ).value.toLowerCase();

    const rows =
        document.querySelectorAll(
            "#transactionTable tbody tr"
        );

    rows.forEach(function(row) {

        const text =
            row.innerText.toLowerCase();

        const categoryMatch =
            !category ||
            text.includes(category);

        const searchMatch =
            !search ||
            text.includes(search);

        row.style.display =
            categoryMatch && searchMatch
                ? ""
                : "none";

    });

}


/* ==========================================================
   SELECT ALL
   ========================================================== */

function toggleAllTransactions() {

    const master =
        document.getElementById(
            "selectAll"
        );

    const checkboxes =
        document.querySelectorAll(
            ".transaction-checkbox"
        );

    checkboxes.forEach(function(checkbox) {

        checkbox.checked =
            master.checked;

    });

}


function selectAllTransactions() {

    const master =
        document.getElementById(
            "selectAll"
        );

    master.checked = true;

    toggleAllTransactions();

}


/* ==========================================================
   DELETE SELECTED
   ========================================================== */

function confirmDeleteSelected() {

    const selected =
        document.querySelectorAll(
            ".transaction-checkbox:checked"
        );

    if (selected.length === 0) {

        alert(
            "Please select at least one transaction."
        );

        return false;
    }

    return confirm(
        "Delete " +
        selected.length +
        " selected transaction(s)?"
    );

}

</script>


</body>
</html>
"""



# ============================================================
# SOCIAL PREVIEW IMAGE (LinkedIn / sharing thumbnail)
# ============================================================

_PREVIEW_CACHE = None


@app.route("/preview.png")
def preview_image():
    """Lavender Mist banner as PNG, drawn with Pillow so link
    previews (LinkedIn etc.) show a proper thumbnail."""
    global _PREVIEW_CACHE
    if _PREVIEW_CACHE is None:
        import io
        import random

        from PIL import Image, ImageDraw, ImageFont

        def font(size, bold=True):
            names = [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
                else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold
                else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
            for name in names:
                try:
                    return ImageFont.truetype(name, size)
                except OSError:
                    continue
            return ImageFont.load_default(size=size)

        img = Image.new("RGB", (1280, 640), "#F6F2FF")
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([18, 18, 1262, 622], radius=42, outline="#C9BFF2", width=4)

        palette = ["#DCD2FF", "#A99BE0", "#6B5FA8", "#C9BFF2", "#8B7FD4", "#E9E2FF"]
        rng = random.Random(132)
        for row in range(7):
            for col in range(7):
                x, y = 930 + col * 44, 64 + row * 44
                d.rounded_rectangle([x, y, x + 34, y + 34], radius=8,
                                    fill=rng.choice(palette))

        d.ellipse([84, 84, 196, 196], fill="#6B5FA8")
        d.text((140, 140), "$", font=font(64), fill="#FFFFFF", anchor="mm")
        d.text((84, 252), "sanjana-132 / FinVault-AI", font=font(30), fill="#6B5FA8")
        d.text((80, 364), "FinVault AI", font=font(92), fill="#4A3F78", anchor="lm")
        d.text((84, 428), "AI-powered personal finance", font=font(38, bold=False),
               fill="#6B5FA8", anchor="lm")
        d.text((84, 480), "& digital receipt vault", font=font(38, bold=False),
               fill="#6B5FA8", anchor="lm")

        x = 84
        for label in ["Python", "Flask", "ML"]:
            w = d.textlength(label, font=font(26)) + 48
            d.rounded_rectangle([x, 536, x + w, 592], radius=28, fill="#E9E2FF",
                                outline="#C9BFF2", width=2)
            d.text((x + w / 2, 564), label, font=font(26), fill="#4A3F78", anchor="mm")
            x += w + 20

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        _PREVIEW_CACHE = buf.getvalue()

    return Response(_PREVIEW_CACHE, mimetype="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


# ============================================================
# DELETE TRANSACTIONS ROUTE
# ============================================================

@app.route(
    "/delete-transactions",
    methods=["POST"]
)
def delete_transaction_route():

    transaction_ids = request.form.getlist(
        "transaction_ids"
    )

    if transaction_ids:

        try:

            transaction_ids = [
                int(transaction_id)
                for transaction_id in transaction_ids
            ]

            delete_transactions(
                transaction_ids
            )

        except ValueError:

            pass

    return redirect(
        url_for("home")
    )


# ============================================================
# HOME ROUTE
# ============================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    error = None
    batch_message = None


    if request.method == "POST":

        try:

            action = request.form.get(
                "action"
            )


            # =================================================
            # SAVE MONTHLY BUDGET
            # =================================================

            if action == "budget":

                monthly_budget = float(request.form.get("monthly_budget", "0"))
                budget_currency = str(request.form.get("budget_currency", "INR")).upper()
                if monthly_budget <= 0:
                    raise ValueError("Enter a monthly budget greater than zero.")
                if not re.fullmatch(r"[A-Z]{3,8}", budget_currency):
                    raise ValueError("Choose a valid budget currency.")
                save_app_settings({
                    "monthly_budget": monthly_budget,
                    "budget_currency": budget_currency,
                })
                batch_message = f"Monthly budget saved: {monthly_budget:,.2f} {budget_currency}."


            # =================================================
            # NORMAL TRANSACTION
            # =================================================

            elif action == "transaction":

                transaction = request.form.get(
                    "transaction",
                    ""
                ).strip()


                if transaction:

                    result = categorize_transaction(
                        transaction
                    )


                    candidate_transaction = {
                        "merchant": result.get("merchant"),
                        "amount": result.get("amount"),
                        "currency": "INR",
                        "transaction_type": result.get("type", "Debit"),
                        "created_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
                    }
                    risk_reasons = assess_transaction_risk(candidate_transaction, get_transactions())
                    transaction_status = result.get("status")
                    if risk_reasons:
                        transaction_status = "Needs Review"
                        batch_message = "Transaction added with a security warning: " + " ".join(risk_reasons)
                    else:
                        batch_message = "Transaction analyzed and saved successfully."

                    save_transaction(

                        merchant=result.get(
                            "merchant"
                        ),

                        amount=result.get(
                            "amount"
                        ),

                        transaction_type=result.get(
                            "type"
                        ),

                        category=result.get(
                            "category"
                        ),

                        confidence=result.get(
                            "confidence"
                        ),

                        method=result.get(
                            "method"
                        ),

                        status=transaction_status,

                        raw_text=transaction,

                        currency="INR",

                        source="transaction"

                    )


            # =================================================
            # MULTIPLE RECEIPTS
            # =================================================

            elif action == "receipt":

                files = request.files.getlist(
                    "receipts"
                )


                valid_files = [
                    file
                    for file in files
                    if file and file.filename
                ]


                if not valid_files:

                    raise ValueError(
                        "Please select at least one receipt image."
                    )


                successful = 0
                failed = 0
                security_review_count = 0
                failed_files = []


                for file in valid_files:

                    try:

                        image_bytes = file.read()


                        receipt = analyze_receipt(
                            image_bytes
                        )

                        receipt_candidate = {
                            "merchant": receipt.get("merchant"),
                            "amount": receipt.get("total_amount"),
                            "currency": receipt.get("currency", "INR"),
                            "transaction_type": "Debit",
                            "created_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
                        }
                        receipt_risk_reasons = assess_transaction_risk(receipt_candidate, get_transactions())


                        # -------------------------------------
                        # SAVE RECEIPT
                        # -------------------------------------

                        save_receipt(

                            merchant=receipt.get(
                                "merchant"
                            ),

                            receipt_date=receipt.get(
                                "date"
                            ),

                            total_amount=receipt.get(
                                "total_amount"
                            ),

                            currency=receipt.get(
                                "currency"
                            ),

                            category=receipt.get(
                                "category"
                            ),

                            items=receipt.get(
                                "items",
                                []
                            )

                        )


                        # -------------------------------------
                        # CONFIDENCE / STATUS
                        # -------------------------------------

                        amount_confidence = receipt.get(
                            "amount_confidence",
                            "Low"
                        )


                        status = (
                            "Confirmed"
                            if amount_confidence == "High" and not receipt_risk_reasons
                            else "Needs Review"
                        )
                        if receipt_risk_reasons:
                            security_review_count += 1
                            print(
                                f"Security review for {file.filename}: "
                                + " ".join(receipt_risk_reasons)
                            )


                        # -------------------------------------
                        # SAVE RECEIPT AS TRANSACTION
                        # -------------------------------------

                        save_transaction(

                            merchant=receipt.get(
                                "merchant"
                            ),

                            amount=receipt.get(
                                "total_amount"
                            ),

                            transaction_type="Debit",

                            category=receipt.get(
                                "category"
                            ),

                            confidence=amount_confidence,

                            method=(
                                "Apple Vision OCR "
                                "+ Gemma 3 4B"
                            ),

                            status=status,

                            raw_text=(
                                f"Receipt: "
                                f"{receipt.get('merchant')}"
                            ),

                            currency=receipt.get(
                                "currency",
                                "INR"
                            ),

                            source="receipt"

                        )


                        successful += 1


                    except Exception as receipt_error:

                        failed += 1


                        failed_files.append(
                            f"{file.filename}: "
                            f"{receipt_error}"
                        )


                        print(
                            f"\nReceipt failed: "
                            f"{file.filename}"
                        )


                        print(
                            f"Reason: "
                            f"{receipt_error}"
                        )


                # -----------------------------------------
                # BATCH SUMMARY
                # -----------------------------------------

                print(
                    "\n===== BATCH RECEIPT SUMMARY ====="
                )


                print(
                    f"Total selected : "
                    f"{len(valid_files)}"
                )


                print(
                    f"Successful     : "
                    f"{successful}"
                )


                print(
                    f"Failed         : "
                    f"{failed}"
                )


                if failed_files:

                    print(
                        "\n===== FAILED RECEIPTS ====="
                    )


                    for failure in failed_files:

                        print(
                            failure
                        )


                if failed == 0:
                    batch_message = f"✓ {successful} receipt(s) processed successfully."
                else:
                    batch_message = f"Processed {successful} receipt(s). {failed} failed."

                if security_review_count:
                    batch_message += f" {security_review_count} transaction(s) were flagged for manual security review."


        except Exception as exc:

            error = str(exc)


    settings = load_app_settings()
    raw_transactions = get_transactions()
    transactions = enrich_transactions(raw_transactions)

    review_count = sum(
        1 for t in transactions
        if t.get("status") == "Needs Review" or t.get("is_flagged")
    )
    flagged_transactions = [t for t in transactions if t.get("risk_reasons")]
    recent_alerts = list(reversed(flagged_transactions))[:8]
    needs_review_or_alerts_count = sum(1 for t in transactions if t.get("is_flagged"))
    insights = build_spending_insights(transactions, settings)
    currencies = sorted(set(["INR", "USD"] + [row["currency"] for row in insights["currency_rows"]]))

    return render_template_string(
        HTML,
        transactions=list(reversed(transactions)),
        categories=CATEGORIES,
        review_count=review_count,
        error=error,
        batch_message=batch_message,
        recent_alerts=recent_alerts,
        flagged_count=needs_review_or_alerts_count,
        monthly_spend=insights["monthly_spend"],
        month_count=insights["month_count"],
        budget_currency=insights["budget_currency"],
        monthly_budget=insights["budget"],
        budget_percent=insights["budget_percent"],
        budget_progress=insights["progress_percent"],
        budget_remaining=insights["budget_remaining"],
        budget_alert=insights["budget_alert"],
        top_category=insights["top_category"],
        top_category_amount=insights["top_category_amount"],
        spending_rows=insights["spending_rows"],
        currency_rows=insights["currency_rows"],
        currencies=currencies,
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1"
    )