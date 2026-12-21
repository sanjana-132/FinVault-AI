import os
import sqlite3
from datetime import datetime

DB_NAME = os.environ.get("FINVAULT_DB_PATH", "finvault.db")


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()

    cursor = conn.cursor()

    # --------------------------------------------------
    # Transaction history
    # --------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            merchant TEXT,
            amount REAL,
            currency TEXT DEFAULT 'INR',
            transaction_type TEXT,
            category TEXT,
            confidence TEXT,
            method TEXT,
            status TEXT,
            source TEXT,
            raw_text TEXT,
            created_at TEXT NOT NULL
        )
    """)

    # --------------------------------------------------
    # Receipt history
    # --------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS receipts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            merchant TEXT,
            receipt_date TEXT,
            total_amount REAL,
            currency TEXT,
            category TEXT,
            created_at TEXT NOT NULL
        )
    """)

    # --------------------------------------------------
    # Receipt items
    # --------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS receipt_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            receipt_id INTEGER NOT NULL,
            item_name TEXT,
            amount REAL,
            FOREIGN KEY (receipt_id)
                REFERENCES receipts(id)
                ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()


def save_transaction(
    merchant,
    amount,
    transaction_type,
    category,
    confidence,
    method,
    status,
    raw_text,
    currency="INR",
    source="transaction",
    created_at=None
):
    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO transactions (
            merchant,
            amount,
            currency,
            transaction_type,
            category,
            confidence,
            method,
            status,
            source,
            raw_text,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        merchant,
        amount,
        currency,
        transaction_type,
        category,
        confidence,
        method,
        status,
        source,
        raw_text,
        created_at or datetime.now().isoformat(timespec="seconds")
    ))

    conn.commit()

    transaction_id = cursor.lastrowid

    conn.close()

    return transaction_id


def save_receipt(
    merchant,
    receipt_date,
    total_amount,
    currency,
    category,
    items
):
    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO receipts (
            merchant,
            receipt_date,
            total_amount,
            currency,
            category,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        merchant,
        receipt_date,
        total_amount,
        currency,
        category,
        created_at or datetime.now().isoformat(timespec="seconds")
    ))

    receipt_id = cursor.lastrowid

    import re

    ignored_items = {
        "cash", "change", "chng", "tender", "subtotal",
        "sub total", "tax", "sales tax", "gst", "vat",
        "total", "totl", "tatl", "net", "amount due",
        "balance due", "total due", "payable", "paid",
        "payment", "credit card", "debit card",
        "customer copy", "receipt", "server", "cashier",
        "table", "thank you", "discount", "disbeth", "savings",
        "tip", "gratuity", "service charge", "void", "refund"
    }

    for item in items or []:

        if isinstance(item, str):
            item_name = item.strip()
            item_amount = None

        elif isinstance(item, dict):
            item_name = (
                item.get("name")
                or item.get("product")
                or item.get("item")
            )

            item_amount = (
                item.get("amount")
                if item.get("amount") is not None
                else item.get("price")
            )

        else:
            continue

        if not isinstance(item_name, str):
            continue

        item_name = item_name.strip()

        if not item_name:
            continue

        normalised = re.sub(
            r"[^a-z0-9]+", " ", item_name.lower()
        ).strip()

        if normalised in ignored_items:
            continue

        if normalised.startswith("thank you"):
            continue

        if re.fullmatch(
            r"[A-Z]{1,3}\d{1,4}",
            item_name.replace(" ", "").upper()
        ):
            continue

        if item_amount is not None:
            try:
                item_amount = float(
                    str(item_amount).replace(",", "").replace("$", "").strip()
                )
            except (TypeError, ValueError):
                item_amount = None

            if item_amount is not None and item_amount < 0:
                continue

        cursor.execute("""
            INSERT INTO receipt_items (
                receipt_id,
                item_name,
                amount
            )
            VALUES (?, ?, ?)
        """, (
            receipt_id,
            item_name,
            item_amount
        ))

    conn.commit()
    conn.close()

    return receipt_id


def get_transactions(limit=100):
    conn = get_connection()

    rows = conn.execute("""
        SELECT *
        FROM transactions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,)).fetchall()

    conn.close()

    return [dict(row) for row in rows]


def get_receipts(limit=100):
    conn = get_connection()

    rows = conn.execute("""
        SELECT *
        FROM receipts
        ORDER BY id DESC
        LIMIT ?
    """, (limit,)).fetchall()

    conn.close()

    return [dict(row) for row in rows]


def delete_transactions(transaction_ids):
    if not transaction_ids:
        return

    conn = get_connection()

    placeholders = ",".join("?" for _ in transaction_ids)

    conn.execute(
        f"""
        DELETE FROM transactions
        WHERE id IN ({placeholders})
        """,
        tuple(transaction_ids)
    )

    conn.commit()
    conn.close()
    
if __name__ == "__main__":
    init_db()
    print("FinVault database initialized successfully.")