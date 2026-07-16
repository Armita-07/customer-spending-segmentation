"""
End-to-end pipeline: raw CSV -> SQL aggregation -> feature engineering
-> K-Means clustering -> PCA visualization.

Run: python main.py
"""
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import run_pipeline
from feature_engineering import build_feature_table
from clustering import scale_features, find_optimal_k, fit_kmeans, label_clusters, NUMERIC_FEATURES
from visualize import plot_elbow_and_silhouette, plot_pca_clusters, plot_cluster_profiles


def main():
    print("=" * 60)
    print("STEP 1: Loading & cleaning transactions, running SQL aggregation")
    print("=" * 60)
    _, agg_tables = run_pipeline()

    print("\n" + "=" * 60)
    print("STEP 2: Feature engineering")
    print("=" * 60)
    features = build_feature_table(agg_tables)
    print(f"Built feature table for {len(features):,} customers.")

    print("\n" + "=" * 60)
    print("STEP 3: Scaling + finding optimal k")
    print("=" * 60)
    X, scaler = scale_features(features)
    best_k, results_df = find_optimal_k(X)
    print(results_df)
    print(f"\nOptimal k (highest silhouette score): {best_k}")
    plot_elbow_and_silhouette(results_df)

    print("\n" + "=" * 60)
    print(f"STEP 4: Fitting K-Means with k={best_k}")
    print("=" * 60)
    km, labels = fit_kmeans(X, best_k)
    features["cluster"] = labels
    features = label_clusters(features)

    print("\nSegment sizes:")
    print(features["segment"].value_counts())

    print("\nSegment profiles (mean feature values):")
    print(features.groupby("segment")[NUMERIC_FEATURES].mean().round(2))

    print("\n" + "=" * 60)
    print("STEP 5: Visualizing with PCA")
    print("=" * 60)
    plot_pca_clusters(X, features)
    plot_cluster_profiles(features, NUMERIC_FEATURES)

    features.to_csv("outputs/customer_segments.csv", index=False)
    print("\nSaved final labeled dataset -> outputs/customer_segments.csv")
    print("\nDone. Check the outputs/ folder for plots and results.")


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    main()
