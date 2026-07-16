"""
Combines the SQL aggregation outputs into a single per-customer feature table
ready for clustering.
"""
import pandas as pd
import numpy as np


def build_feature_table(agg_tables: dict) -> pd.DataFrame:
    spend = agg_tables["spend_summary"]
    emi = agg_tables["emi_ratio"]
    disc = agg_tables["discretionary"]
    recency = agg_tables["recency"]

    df = spend.merge(emi, on="customer_id", how="left")
    df = df.merge(disc, on="customer_id", how="left")
    df = df.merge(recency, on="customer_id", how="left")

    df[["emi_spend", "discretionary_spend"]] = df[["emi_spend", "discretionary_spend"]].fillna(0)

    df["savings_rate"] = np.where(
        df["total_credit"] > 0,
        (df["total_credit"] - df["total_spend"]) / df["total_credit"],
        0
    )
    df["emi_ratio"] = np.where(
        df["total_spend"] > 0, df["emi_spend"] / df["total_spend"], 0
    )
    df["discretionary_ratio"] = np.where(
        df["total_spend"] > 0, df["discretionary_spend"] / df["total_spend"], 0
    )

    df["last_txn_date"] = pd.to_datetime(df["last_txn_date"])
    reference_date = df["last_txn_date"].max()
    df["recency_days"] = (reference_date - df["last_txn_date"]).dt.days

    # Clip extreme outliers (top/bottom 1%) so K-Means isn't skewed
    for col in ["total_spend", "total_credit", "avg_debit_amount"]:
        lower, upper = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(lower, upper)

    feature_cols = [
        "customer_id", "total_spend", "total_credit", "avg_debit_amount",
        "txn_count", "savings_rate", "emi_ratio", "discretionary_ratio", "recency_days"
    ]
    return df[feature_cols].fillna(0)


if __name__ == "__main__":
    from preprocessing import run_pipeline
    _, agg_tables = run_pipeline()
    features = build_feature_table(agg_tables)
    print(features.describe())
    print(features.head())
