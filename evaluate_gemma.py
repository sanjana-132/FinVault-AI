import subprocess
import re
from collections import defaultdict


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


TEST_CASES = [

    # Food & Dining
    ("Rs. 650 spent at a local bakery", "Food & Dining"),
    ("Rs. 420 paid for a dosa breakfast at Saravana Bhavan", "Food & Dining"),

    # Transportation
    ("Rs. 280 charged for a Rapido bike ride", "Transportation"),
    ("Rs. 1450 paid for an Ola airport cab", "Transportation"),

    # Household
    ("Rs. 1250 spent on household cleaning supplies", "Household"),
    ("Rs. 900 paid for kitchen storage containers", "Household"),

    # Healthcare
    ("Rs. 850 paid to Apollo Pharmacy", "Healthcare"),
    ("Rs. 1600 paid for a dental consultation", "Healthcare"),

    # Shopping & Personal Care
    ("Rs. 2200 spent on a pair of shoes from a local store", "Shopping & Personal Care"),
    ("Rs. 700 paid for a haircut and grooming service", "Shopping & Personal Care"),

    # Subscriptions & Bills
    ("Rs. 799 charged for a Spotify Premium subscription", "Subscriptions & Bills"),
    ("Rs. 599 paid for a mobile data recharge", "Subscriptions & Bills"),

    # Family & Gifts
    ("Rs. 1500 spent on a birthday gift for my sister", "Family & Gifts"),
    ("Rs. 800 given as a family celebration gift", "Family & Gifts"),

    # Entertainment & Leisure
    ("Rs. 450 paid for a movie ticket at a cinema", "Entertainment & Leisure"),
    ("Rs. 900 spent on a weekend amusement park visit", "Entertainment & Leisure"),

    # Other
    ("Rs. 350 paid for document photocopy and printing", "Other"),
    ("Rs. 1200 paid for an administrative service", "Other"),

    # Investment & Savings
    ("Rs. 5000 invested through a monthly mutual fund SIP", "Investment & Savings"),
    ("Rs. 10000 deposited into a fixed deposit", "Investment & Savings"),
]


def classify_transaction(transaction):
    prompt = f"""
You are an expense categorization system.

Classify the transaction into EXACTLY ONE of these categories:

{", ".join(CATEGORIES)}

Transaction:
{transaction}

Rules:
- Food delivery, restaurants, meals, snacks, groceries -> Food & Dining
- Taxi, cab, bus, metro, train travel, rideshare -> Transportation
- Household goods, cleaning supplies, kitchen items -> Household
- Medicine, pharmacy, doctor, dentist, hospital -> Healthcare
- Clothing, shoes, salon, grooming, cosmetics -> Shopping & Personal Care
- Streaming, telecom recharge, recurring digital services -> Subscriptions & Bills
- Gifts and family-related spending -> Family & Gifts
- Cinema, amusement parks, leisure activities -> Entertainment & Leisure
- Investments, SIPs, mutual funds, deposits -> Investment & Savings
- Otherwise -> Other

Return ONLY the category name.
"""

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

    output = result.stdout.strip()

    # Find one of the exact allowed category names
    for category in sorted(CATEGORIES, key=len, reverse=True):
        if category.lower() in output.lower():
            return category

    return f"UNPARSED: {output}"


print("\n========================================")
print("   FINVAULT GEMMA UNSEEN TEST")
print("========================================\n")

results = []

for i, (transaction, expected) in enumerate(TEST_CASES, 1):

    print(f"[{i}/{len(TEST_CASES)}] {transaction}")

    try:
        predicted = classify_transaction(transaction)

    except Exception as e:
        predicted = f"ERROR: {e}"

    correct = predicted == expected

    results.append({
        "transaction": transaction,
        "expected": expected,
        "predicted": predicted,
        "correct": correct
    })

    print("Expected :", expected)
    print("Predicted:", predicted)
    print("Result   :", "✓ CORRECT" if correct else "✗ WRONG")
    print("-" * 70)


# ------------------------------------------------------------
# Overall accuracy
# ------------------------------------------------------------

correct_count = sum(r["correct"] for r in results)
total = len(results)

accuracy = correct_count / total

print("\n========================================")
print("             FINAL RESULT")
print("========================================")

print(f"Correct: {correct_count}/{total}")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")


# ------------------------------------------------------------
# Per-category results
# ------------------------------------------------------------

category_results = defaultdict(lambda: [0, 0])

for r in results:
    category_results[r["expected"]][1] += 1

    if r["correct"]:
        category_results[r["expected"]][0] += 1


print("\n===== PER-CATEGORY RESULTS =====")

for category in CATEGORIES:
    correct_cat, total_cat = category_results[category]

    if total_cat:
        acc = correct_cat / total_cat

        print(
            f"{category:30} "
            f"{correct_cat}/{total_cat} "
            f"({acc * 100:.1f}%)"
        )