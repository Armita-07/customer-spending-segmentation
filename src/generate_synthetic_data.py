"""
Generates a realistic synthetic bank-transactions dataset so the pipeline
can be demoed without needing to download a real dataset first.

Run: python src/generate_synthetic_data.py
Output: data/transactions.csv
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

np.random.seed(42)

N_CUSTOMERS = 5000
CATEGORIES_DEBIT = ["shopping", "entertainment", "groceries", "emi", "rent", "utilities", "travel", "dining"]
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 12, 31)


def random_dates(n, start=START_DATE, end=END_DATE):
    delta_days = (end - start).days
    return [start + timedelta(days=int(x)) for x in np.random.randint(0, delta_days, n)]


def generate_customer_profile():
    """Assigns each customer a latent 'archetype' that drives their transaction behavior."""
    archetype = np.random.choice(
        ["high_spender", "saver", "emi_heavy", "balanced"],
        p=[0.25, 0.30, 0.20, 0.25]
    )
    return archetype


def generate_transactions_for_customer(customer_id, archetype):
    rows = []

    if archetype == "high_spender":
        n_txns = np.random.randint(40, 80)
        salary = np.random.uniform(40000, 90000)
        spend_multiplier = np.random.uniform(0.75, 0.95)
        emi_share = 0.05
        discretionary_share = 0.55
    elif archetype == "saver":
        n_txns = np.random.randint(10, 30)
        salary = np.random.uniform(35000, 80000)
        spend_multiplier = np.random.uniform(0.30, 0.50)
        emi_share = 0.05
        discretionary_share = 0.15
    elif archetype == "emi_heavy":
        n_txns = np.random.randint(20, 45)
        salary = np.random.uniform(30000, 70000)
        spend_multiplier = np.random.uniform(0.60, 0.80)
        emi_share = 0.45
        discretionary_share = 0.15
    else:  # balanced
        n_txns = np.random.randint(20, 45)
        salary = np.random.uniform(35000, 75000)
        spend_multiplier = np.random.uniform(0.45, 0.65)
        emi_share = 0.15
        discretionary_share = 0.30

    # Monthly salary credits
    for month in range(1, 13):
        credit_date = datetime(2024, month, np.random.randint(1, 5))
        rows.append({
            "customer_id": customer_id,
            "transaction_date": credit_date.strftime("%Y-%m-%d"),
            "amount": round(salary * np.random.uniform(0.95, 1.05), 2),
            "transaction_type": "credit",
            "category": "salary",
        })

    total_spend_budget = salary * 12 * spend_multiplier
    dates = random_dates(n_txns)

    for i in range(n_txns):
        r = np.random.random()
        if r < emi_share:
            category = "emi"
        elif r < emi_share + discretionary_share:
            category = np.random.choice(["shopping", "entertainment", "travel", "dining"])
        else:
            category = np.random.choice(["groceries", "rent", "utilities"])

        amount = round(max(50, np.random.exponential(total_spend_budget / n_txns)), 2)
        rows.append({
            "customer_id": customer_id,
            "transaction_date": dates[i].strftime("%Y-%m-%d"),
            "amount": amount,
            "transaction_type": "debit",
            "category": category,
        })

    return rows


def main():
    all_rows = []
    for cid in range(1, N_CUSTOMERS + 1):
        archetype = generate_customer_profile()
        all_rows.extend(generate_transactions_for_customer(f"CUST{cid:05d}", archetype))

    df = pd.DataFrame(all_rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle rows

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "transactions.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} transactions for {N_CUSTOMERS:,} customers -> {out_path}")


if __name__ == "__main__":
    main()
