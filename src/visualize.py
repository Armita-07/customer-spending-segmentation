"""
Reduces feature space to 2D with PCA and plots the K-Means clusters.
"""
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

sns.set_style("whitegrid")


def plot_elbow_and_silhouette(results_df, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(results_df["k"], results_df["inertia"], marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(results_df["k"], results_df["silhouette"], marker="o", color="orange")
    axes[1].set_title("Silhouette Score by k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette Score")

    plt.tight_layout()
    path = os.path.join(out_dir, "k_selection.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_pca_clusters(X, df, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(X)

    plot_df = df.copy()
    plot_df["pca1"] = components[:, 0]
    plot_df["pca2"] = components[:, 1]

    plt.figure(figsize=(9, 7))
    sns.scatterplot(
        data=plot_df, x="pca1", y="pca2", hue="segment",
        palette="Set2", alpha=0.7, s=40
    )
    explained = pca.explained_variance_ratio_.sum() * 100
    plt.title(f"Customer Segments (PCA 2D projection, {explained:.1f}% variance explained)")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    path = os.path.join(out_dir, "pca_clusters.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")
    return plot_df


def plot_cluster_profiles(df, feature_cols, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    profile = df.groupby("segment")[feature_cols].mean()

    plt.figure(figsize=(10, 6))
    sns.heatmap(profile, annot=True, fmt=".2f", cmap="YlGnBu")
    plt.title("Cluster Feature Profiles (mean values)")
    plt.tight_layout()

    path = os.path.join(out_dir, "cluster_profiles.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")
