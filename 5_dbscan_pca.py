import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.cluster import DBSCAN as DBSCANModel
from sklearn.decomposition import PCA

from DBSCAN import original_reference_labels, run_experiments, validate_features
from common import CSV_DIR, IMG_DIR, load_B

N_COMP = 5
PLOT_CONFIGS = (
    ("pca_2d", 6, 0.592),
    ("pca_5d", 9, 1.007),
)
COMPOSITION_CONFIGS = PLOT_CONFIGS


def pca_space(X):
    Xv = validate_features(X.to_numpy())
    pca = PCA(n_components=N_COMP)
    coords = pca.fit_transform(Xv)
    names = [f"PC{i + 1}" for i in range(N_COMP)]

    pd.DataFrame(coords[:, :2], columns=names[:2]).to_csv(
        CSV_DIR / "5_pca_2d.csv", index=False
    )
    pd.DataFrame(coords, columns=names).to_csv(CSV_DIR / "5_pca_5d.csv", index=False)
    loadings = pd.DataFrame(pca.components_, index=names, columns=X.columns)
    loadings.to_csv(CSV_DIR / "5_pca_loadings.csv", float_format="%.4f")
    return coords


def plot_clusters(ax, coords, labels, space, min_samples, eps):
    noise = labels == -1
    cluster_labels = sorted(
        np.unique(labels[~noise]),
        key=lambda label: (-np.count_nonzero(labels == label), label),
    )
    dimension = "2D" if space == "pca_2d" else "5D"

    if cluster_labels:
        color_by_cluster = {
            label: index for index, label in enumerate(cluster_labels)
        }
        cluster_colors = np.array(
            [color_by_cluster[label] for label in labels[~noise]]
        )
        palette = ["#1f77b4", "#ff7f0e"][:len(cluster_labels)]
        if len(cluster_labels) > 2:
            palette.extend(
                plt.get_cmap("turbo")(np.linspace(0, 1, len(cluster_labels) - 2))
            )
        ax.scatter(
            coords[~noise, 0],
            coords[~noise, 1],
            c=cluster_colors,
            cmap=ListedColormap(palette),
            vmin=0,
            vmax=max(len(cluster_labels) - 1, 1),
            s=8,
            linewidths=0,
        )
    if noise.any():
        ax.scatter(
            coords[noise, 0],
            coords[noise, 1],
            color="black",
            marker="x",
            s=12,
            linewidths=0.5,
        )

    ax.set_title(
        f"PCA {dimension}: min_samples={min_samples}, eps={eps:g}\n"
        f"{len(cluster_labels)} clusters, {int(noise.sum())} noise"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    return len(cluster_labels), int(noise.sum())


def print_cluster_composition(spaces, y, configs=COMPOSITION_CONFIGS):
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional.")
    if not configs:
        raise ValueError("At least one DBSCAN composition config is required.")

    classes = sorted(np.unique(y))
    for space, min_samples, eps in configs:
        Xv = validate_features(spaces[space])
        if len(y) != len(Xv):
            raise ValueError("y must have one class label for each row in X.")
        labels = DBSCANModel(eps=eps, min_samples=min_samples).fit_predict(Xv)
        cluster_ids = sorted(label for label in np.unique(labels) if label != -1)
        row_ids = cluster_ids + ([-1] if np.any(labels == -1) else [])
        counts = pd.crosstab(
            pd.Series(labels, name="cluster"),
            pd.Series(y, name="class"),
        ).reindex(index=row_ids, columns=classes, fill_value=0)
        counts.index = [
            f"cluster {label}" if label != -1 else "noise (-1)"
            for label in row_ids
        ]

        cluster_composition = counts.div(counts.sum(axis=1), axis=0).mul(100)
        class_distribution = counts.div(counts.sum(axis=0), axis=1).mul(100)
        combined = (
            counts.astype(str)
            + " - "
            + cluster_composition.round(1).astype(str)
            + " - "
            + class_distribution.round(1).astype(str)
        )
        print(
            f"\n{space}: min_samples={min_samples}, eps={eps:g}; "
            f"{len(cluster_ids)} clusters, {int(np.sum(labels == -1))} noise"
        )
        print(
            "\nCell format: count - class composition within cluster (%) - "
            "share of class in cluster (%):"
        )
        print(combined.to_string())


def main():
    X, y = load_B()
    reference_labels = original_reference_labels(X.to_numpy())
    pca_coords = pca_space(X)
    spaces = {
        "pca_2d": pca_coords[:, :2],
        "pca_5d": pca_coords,
    }

    for name, data in spaces.items():
        results, labels, _ = run_experiments(data, reference_labels)
        results.to_csv(CSV_DIR / f"5_dbscan_{name}_experiments.csv", index=False)
        labels.to_csv(CSV_DIR / f"5_dbscan_{name}_labels.csv", index=False)
        print(
            f"Saved {name} experiments and labels "
            f"({len(results)} parameter pairs)."
        )

    fig, axes = plt.subplots(
        1, len(PLOT_CONFIGS), figsize=(9 * len(PLOT_CONFIGS), 7), squeeze=False
    )
    for ax, (space, min_samples, eps) in zip(axes.flat, PLOT_CONFIGS):
        labels = DBSCANModel(eps=eps, min_samples=min_samples).fit_predict(
            spaces[space]
        )
        n_clusters, noise_count = plot_clusters(
            ax, spaces[space], labels, space, min_samples, eps
        )
        print(
            f"{space}: {n_clusters} clusters, "
            f"{noise_count} noise points."
        )
    fig.tight_layout()
    output_path = IMG_DIR / "5_dbscan_pca_clusters_comparison.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved combined plot to {output_path}.")

    print_cluster_composition(spaces, y)


if __name__ == "__main__":
    main()
