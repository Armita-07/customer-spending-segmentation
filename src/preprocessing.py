"""
Loads raw transactions CSV, cleans it, and loads it into a local SQLite DB
so we can demonstrate SQL aggregation before feature engineering in pandas.
"""
import os
import sqlite3
import pandas as pd

RAW_PATH = os.path.join("data", "transactions.csv")
DB_PATH = os.path.join("data", "transactions.db")

# Map your dataset's column names to the expected schema here if they differ
COLUMN_MAP = {
    "customer_id": "customer_id",
    "transaction_date": "transaction_date",
    "amount": "amount",
    "transaction_type": "transaction_type",
    "category": "category",
}


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No dataset found at {path}. Run `python src/generate_synthetic_data.py` "
            f"or place your own transactions.csv in data/."
        )
    df = pd.read_csv(path)
    df = df.rename(columns={v: k for k, v in COLUMN_MAP.items()})
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["customer_id", "amount", "transaction_type"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").abs()
    df = df.dropna(subset=["amount"])
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    df = df.dropna(subset=["transaction_date"])
    df["transaction_type"] = df["transaction_type"].str.lower().str.strip()
    df["category"] = df.get("category", "other").fillna("other").str.lower().str.strip()
    df = df[df["transaction_type"].isin(["debit", "credit"])]
    return df.reset_index(drop=True)


def load_to_sqlite(df: pd.DataFrame, db_path=DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    df.to_sql("transactions", conn, if_exists="replace", index=False)
    return conn


def run_sql_aggregations(conn: sqlite3.Connection) -> dict:
    """Runs the core SQL queries and returns them as DataFrames keyed by name."""
    queries = {
        "spend_summary": """
            SELECT
                customer_id,
                SUM(CASE WHEN transaction_type = 'debit' THEN amount ELSE 0 END)  AS total_spend,
                SUM(CASE WHEN transaction_type = 'credit' THEN amount ELSE 0 END) AS total_credit,
                COUNT(*) AS txn_count,
                AVG(CASE WHEN transaction_type = 'debit' THEN amount END) AS avg_debit_amount
            FROM transactions GROUP BY customer_id
        """,
        "emi_ratio": """
            SELECT
                customer_id,
                SUM(CASE WHEN category = 'emi' THEN amount ELSE 0 END) AS emi_spend
            FROM transactions GROUP BY customer_id
        """,
        "discretionary": """
            SELECT
                customer_id,
                SUM(CASE WHEN category IN ('shopping','entertainment','travel','dining') THEN amount ELSE 0 END) AS discretionary_spend
            FROM transactions GROUP BY customer_id
        """,
        "recency": """
            SELECT customer_id, MAX(transaction_date) AS last_txn_date
            FROM transactions GROUP BY customer_id
        """,
    }
    return {name: pd.read_sql(q, conn) for name, q in queries.items()}


def run_pipeline(raw_path=RAW_PATH):
    df = load_raw(raw_path)
    df = clean(df)
    conn = load_to_sqlite(df)
    agg_tables = run_sql_aggregations(conn)
    conn.close()
    return df, agg_tables


if __name__ == "__main__":
    df, agg_tables = run_pipeline()
    print(f"Loaded and cleaned {len(df):,} transactions.")
    for name, table in agg_tables.items():
        print(f"\n{name} (first 3 rows):")
        print(table.head(3))
