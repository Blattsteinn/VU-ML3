"""Hierarchinio klasterizavimo parametru (linkage, metric, k) tyrimas."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

from common import REZ_DIR, IMG_DIR, load_B


# Tiriami jungimo metodai (cityblock = Manhattan atstumas)
METHODS = [
    ("ward", "euclidean"),
    ("complete", "euclidean"),
    ("complete", "cityblock"),
    ("average", "euclidean"),
    ("average", "cityblock"),
]
K_RANGE = range(2, 9)


def print_largest_jumps(Z, method, metric):
    distances = Z[:, 2]
    # Gretimu jungimo atstumu skirtumai, 10 didziausiu suoliu
    jumps = np.diff(distances)
    indices = np.argsort(jumps)[-10:][::-1]
    print(f"\n{method} / {metric}")
    for i in indices:
        print(
            f"{distances[i]:.4f} -> {distances[i+1]:.4f} | "
            f"šuolis: {jumps[i]:.4f} | "
            f"klasterių prieš jungimą: {len(distances)-i}"
        )


def save_dendrogram(Z, method, metric):
    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=8, ax=ax)
    ax.set_title(
        f"Hierarchinio klasterizavimo dendrograma\n"
        f"linkage={method}, metric={metric}"
    )
    ax.set_xlabel("Klasteriai")
    ax.set_ylabel("Jungimo atstumas")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG_DIR / f"4_dendrogram_{method}_{metric}.png", dpi=200)
    plt.close(fig)


def plot_silhouette(results_df):
    fig, ax = plt.subplots(figsize=(11, 6))
    for (method, metric), group in results_df.groupby(["linkage", "metric"]):
        ax.plot(group["k_actual"], group["Silhouette"], marker="o", label=f"{method} / {metric}")
    ax.set_title("Hierarchinio klasterizavimo parametrų palyginimas")
    ax.set_xlabel("Klasterių skaičius k")
    ax.set_ylabel("Silhouette")
    ax.set_xticks(sorted(results_df["k_actual"].unique()))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "4_hierarchical_silhouette_comparison.png", dpi=200)
    plt.close(fig)


def main():
    X, _ = load_B()
    Xv = X.to_numpy()
    print("Duomenų forma:", X.shape)
    print("Požymių skaičius:", X.shape[1])

    results = []
    for method, metric in METHODS:
        print(f"\nTiriama: linkage={method}, metric={metric}")
        Z = linkage(Xv, method=method, metric=metric)
        print_largest_jumps(Z, method, metric)
        save_dendrogram(Z, method, metric)

        # Skirtingu k reiksmiu vertinimas
        for k in K_RANGE:
            labels = fcluster(Z, t=k, criterion="maxclust")
            results.append({
                "linkage": method,
                "metric": metric,
                "k_requested": k,
                "k_actual": len(np.unique(labels)),
                "Silhouette": silhouette_score(Xv, labels, metric=metric),
                "CH": calinski_harabasz_score(Xv, labels),
                "DB": davies_bouldin_score(Xv, labels),
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(REZ_DIR / "4_hierarchical_parametrai.csv", index=False)
    print("\nPARAMETRŲ TYRIMO REZULTATAI")
    print(results_df.round(4).to_string(index=False))

    plot_silhouette(results_df)
    print(f"\nGrafikai issaugoti i {IMG_DIR}")


if __name__ == "__main__":
    main()
