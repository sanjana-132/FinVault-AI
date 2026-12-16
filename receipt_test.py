import json
import ollama

IMAGE_PATH = "receipt_sample.png"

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

prompt = f"""
You are FinVault's receipt-processing AI.

Analyze the uploaded receipt image and extract:

1. merchant
2. date
3. total_amount
4. currency
5. category
6. items

Choose exactly one category from:

{", ".join(CATEGORIES)}

Category rules:

Food & Dining:
Restaurants, food delivery, groceries, meals, snacks, beverages,
cafes, bakeries and other food-related purchases.

Transportation:
Taxi, cab, bus, metro, train, rideshare, fuel, parking
and other transportation-related expenses.

Household:
Home maintenance, hardware, cleaning supplies, kitchen items,
furniture, appliances, home improvement and other household goods.

Healthcare:
Medicine, pharmacy, doctor, dentist, hospital, medical tests
and other healthcare-related expenses.

Shopping & Personal Care:
Clothing, footwear, cosmetics, salon, grooming,
personal-care products and general retail purchases.

Subscriptions & Bills:
Streaming services, telecom, internet, recurring digital services,
electricity and other recurring bills.

Family & Gifts:
Gifts, family-related spending and family celebrations.

Entertainment & Leisure:
Cinema, amusement parks, games, recreation, hobbies
and other leisure activities.

Other:
Use this only when the transaction does not clearly belong
to any of the categories above.

Investment & Savings:
Mutual funds, SIPs, fixed deposits, recurring deposits,
shares, savings products and other investment-related transactions.

IMPORTANT:
- For receipts, determine the category primarily from the purchased
  items and their purpose, NOT just from the merchant/store name.
- For example, a hardware store selling paint, tools or home-maintenance
  supplies should be categorized as Household.
- A pharmacy purchase should be Healthcare.
- A bakery or restaurant purchase should be Food & Dining.
- Do not invent information.
- Use the final total shown on the receipt.
- Extract the individual purchased items when they are visible.

Return ONLY valid JSON in this exact structure:

{{
  "merchant": "...",
  "date": "...",
  "total_amount": 0.00,
  "currency": "...",
  "category": "...",
  "items": [
    {{
      "name": "...",
      "amount": 0.00
    }}
  ]
}}
"""

with open(IMAGE_PATH, "rb") as f:
    image_bytes = f.read()

response = ollama.chat(
    model="gemma3:4b-it-qat",
    messages=[
        {
            "role": "user",
            "content": prompt,
            "images": [image_bytes],
        }
    ],
)

print("\n===== FINVAULT RECEIPT ANALYSIS =====\n")
print(response["message"]["content"])