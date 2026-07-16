"""
Scales features, finds the optimal k via elbow + silhouette score,
and fits the final K-Means model.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

NUMERIC_FEATURES = [
    "total_spend", "total_credit", "avg_debit_amount",
    "txn_count", "savings_rate", "emi_ratio", "discretionary_ratio", "recency_days"
]


def scale_features(df: pd.DataFrame):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[NUMERIC_FEATURES])
    return X, scaler


def find_optimal_k(X, k_range=range(2, 9)):
    """Returns (best_k, results_df) using silhouette score as the deciding metric."""
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertia = km.inertia_
        sil = silhouette_score(X, labels)
        results.append({"k": k, "inertia": inertia, "silhouette": sil})

    results_df = pd.DataFrame(results)
    best_k = int(results_df.loc[results_df["silhouette"].idxmax(), "k"])
    return best_k, results_df


def fit_kmeans(X, k):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    return km, labels


def label_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assigns a human-readable archetype label to each cluster based on the
    cluster's mean feature values relative to the overall population.
    """
    profile = df.groupby("cluster")[NUMERIC_FEATURES].mean()
    overall = df[NUMERIC_FEATURES].mean()

    labels = {}
    for cluster_id, row in profile.iterrows():
        if row["emi_ratio"] > overall["emi_ratio"] * 1.3:
            labels[cluster_id] = "EMI-Heavy"
        elif row["savings_rate"] > overall["savings_rate"] * 1.2:
            labels[cluster_id] = "Savers"
        elif row["total_spend"] > overall["total_spend"] * 1.2 and row["discretionary_ratio"] > overall["discretionary_ratio"]:
            labels[cluster_id] = "High Spenders"
        else:
            labels[cluster_id] = "Balanced"

    df["segment"] = df["cluster"].map(labels)
    return df


if __name__ == "__main__":
    from preprocessing import run_pipeline
    from feature_engineering import build_feature_table

    _, agg_tables = run_pipeline()
    features = build_feature_table(agg_tables)

    X, scaler = scale_features(features)
    best_k, results_df = find_optimal_k(X)
    print(f"Optimal k by silhouette score: {best_k}")
    print(results_df)

    km, labels = fit_kmeans(X, best_k)
    features["cluster"] = labels
    features = label_clusters(features)
    print(features["segment"].value_counts())
