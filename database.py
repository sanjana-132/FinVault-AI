import sqlite3
from datetime import datetime

DB_NAME = "finvault.db"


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
    source="transaction"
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
        datetime.now().isoformat(timespec="seconds")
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
        datetime.now().isoformat(timespec="seconds")
    ))

    receipt_id = cursor.lastrowid

    for item in items:

        cursor.execute("""
            INSERT INTO receipt_items (
                receipt_id,
                item_name,
                amount
            )
            VALUES (?, ?, ?)
        """, (
            receipt_id,
            item.get("name"),
            item.get("amount")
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