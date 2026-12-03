import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.spatial.distance import pdist
from sklearn.metrics import silhouette_samples

from common import CSV_DIR, REZ_DIR, IMG_DIR, RANDOM_STATE, load_B

K = 2
INIT = "random_partition"
SEED = RANDOM_STATE
GRID_RUNS = [("random_partition", RANDOM_STATE), ("random_coords", 2)]
COLORS = np.array(plt.get_cmap("tab10").colors)


def tsne_coords(Xv):
    path = REZ_DIR / "4_tsne_2d.csv"
    if (CSV_DIR / path.name).exists():
        coords = pd.read_csv(CSV_DIR / path.name).to_numpy()
        if coords.shape[0] == Xv.shape[0]:
            return coords
    coords = TSNE(
        n_components=2, perplexity=30, init="pca", random_state=RANDOM_STATE
    ).fit_transform(Xv)
    pd.DataFrame(coords, columns=["tsne1", "tsne2"]).to_csv(path, index=False)
    return coords


def rank_labels(labels):
    order = np.argsort(-np.bincount(labels, minlength=K))
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return mapping[labels]


def fmt(value, digits):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def cluster_profile(Xv, labels, y):
    share = pd.crosstab(labels, y, normalize="index").mul(100).round(1)
    sizes = np.bincount(labels, minlength=K)
    share.insert(0, "size", sizes)
    share.insert(1, "size_pct", (100 * sizes / sizes.sum()).round(1))
    values = silhouette_samples(Xv, labels)
    share["silhouette"] = [round(values[labels == c].mean(), 3) for c in range(K)]
    share.index.name = "cluster"
    return share


def cluster_spread(X, labels):
    rows = []
    for c in range(K):
        members = X[labels == c]
        iqr = members["X_Perimeter"].quantile(0.75) - members["X_Perimeter"].quantile(0.25)
        rows.append({"cluster": c, "mean_distance": pdist(members.to_numpy()).mean(), "X_Perimeter_IQR": iqr})
    return pd.DataFrame(rows).set_index("cluster").round(2)


def plot_grid(coords, results, labels):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, (init, seed) in zip(axes.ravel(), GRID_RUNS):
        row = results[(results["init"] == init) & (results["random_state"] == seed)].iloc[0]
        run_labels = rank_labels(labels[f"{init}_{seed}"].to_numpy())
        ax.scatter(coords[:, 0], coords[:, 1], c=COLORS[run_labels], s=5, linewidths=0)
        ax.set_title(
            f"{init}, random_state = {seed}\nE = {fmt(row['E'], 0)}, siluetas = {fmt(row['silhouette'], 3)}\ndydžiai {row['sizes']}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"k-means, k={K}: suskirstymai A ir B (t-SNE 2D projekcija)", fontsize=12)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "4_kmeans_tsne_grid.png", dpi=130)
    plt.close(fig)


def plot_chosen(coords, labels, error):
    counts = np.bincount(labels, minlength=K)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2, 1]})
    for c in range(K):
        mask = labels == c
        ax1.scatter(coords[mask, 0], coords[mask, 1], s=7, color=COLORS[c], label=f"klasteris {c}")
    ax1.legend(markerscale=3)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title(f"Pasirinktas paleidimas: init={INIT}, seed={SEED}, E={error:.0f}")
    ax2.bar(range(K), counts, color=COLORS[:K])
    for c in range(K):
        ax2.text(c, counts[c], f"{counts[c]}\n({100 * counts[c] / counts.sum():.1f}%)", ha="center", va="bottom")
    ax2.set_xticks(range(K))
    ax2.set_xlabel("klasteris")
    ax2.set_ylabel("objektų skaičius")
    ax2.set_ylim(0, counts.max() * 1.2)
    ax2.set_title("Klasterių dydžiai")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "4_kmeans_chosen.png", dpi=150)
    plt.close(fig)


def main():
    X, y = load_B()
    Xv = X.to_numpy()
    results = pd.read_csv(CSV_DIR / "4_kmeans_experiments.csv")
    labels = pd.read_csv(CSV_DIR / "4_kmeans_all_labels.csv")
    coords = tsne_coords(Xv)

    chosen = rank_labels(labels[f"{INIT}_{SEED}"].to_numpy())
    error = results[(results["init"] == INIT) & (results["random_state"] == SEED)]["E"].iloc[0]
    profile = cluster_profile(Xv, chosen, y)
    class_in_cluster = pd.crosstab(chosen, y, normalize="columns").mul(100).round(1)
    class_in_cluster.index.name = "cluster"
    medians = (X.groupby(chosen).median() - X.median()).round(2).T

    profile.to_csv(REZ_DIR / "4_kmeans_class_share.csv")
    class_in_cluster.to_csv(REZ_DIR / "4_kmeans_class_in_cluster.csv")
    medians.to_csv(REZ_DIR / "4_kmeans_median_diff.csv")
    pd.DataFrame({"cluster": chosen}).to_csv(REZ_DIR / "4_kmeans_labels.csv", index=False)

    plot_grid(coords, results, labels)
    plot_chosen(coords, chosen, error)

    print(f"pasirinktas paleidimas: k = {K}, init = {INIT}, random_state = {SEED}, E = {error:.4f}")
    print()
    print("klasiu dalis klasteriuose, % (eilutes suma 100), ir klasterio siluetas:")
    print(profile.rename(columns={"size": "dydis", "size_pct": "dydis_proc", "silhouette": "siluetas"})
          .rename_axis(index="klasteris", columns="klase").to_string())
    print()
    print("klases objektu dalis klasteriuose, % (stulpelio suma 100):")
    print(class_in_cluster.rename_axis(index="klasteris", columns="klase").to_string())
    print()
    partition_b = rank_labels(labels["random_coords_2"].to_numpy())
    print("suskirstymas A (eilutes) ir suskirstymas B (stulpeliai):")
    print(pd.crosstab(chosen, partition_b, rownames=["A"], colnames=["B"]).to_string())
    print()
    print("klasteriu isbarstymas (vidutinis atstumas tarp objektu, X_Perimeter IQR):")
    print(cluster_spread(X, chosen).rename(columns={"mean_distance": "vid_atstumas"})
          .rename_axis("klasteris").to_string())
    print()
    print("pozymiu medianos nuokrypis nuo bendros medianos (IQR vienetais):")
    print(medians.rename_axis(index="pozymis", columns="klasteris").to_string())


if __name__ == "__main__":
    main()