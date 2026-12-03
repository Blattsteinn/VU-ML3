import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.cluster import DBSCAN as DBSCANModel
from sklearn.manifold import TSNE

from DBSCAN import estimate_knee_eps, validate_features
from common import CSV_DIR, REZ_DIR, IMG_DIR, RANDOM_STATE, load_B

N_COMP = 5
MIN_SAMPLES = 8


def tsne_space(Xv, n_components):
    # skaitoma is csv/ (jei jau sugeneruota), naujai apskaiciuota rasoma i rezultatai/
    path = REZ_DIR / f"5_tsne_{n_components}d.csv"
    if (CSV_DIR / path.name).exists():
        coords = pd.read_csv(CSV_DIR / path.name).to_numpy(dtype=float)
        if coords.shape == (Xv.shape[0], n_components) and np.isfinite(coords).all():
            return coords

    if n_components == 5:
        print("running t-SNE 5D with method=exact, this can take several minutes")
    coords = TSNE(
        n_components=n_components,
        perplexity=min(30, Xv.shape[0] - 1),
        init="pca",
        method="exact" if n_components > 3 else "barnes_hut",
        learning_rate="auto",
        random_state=RANDOM_STATE,
    ).fit_transform(Xv)
    names = [f"tsne{i + 1}" for i in range(n_components)]
    pd.DataFrame(coords, columns=names).to_csv(path, index=False)
    return coords


def plot_clusters(ax, coords, labels, space, min_samples, eps):
    noise = labels == -1
    cluster_labels = sorted(
        np.unique(labels[~noise]),
        key=lambda label: (-np.count_nonzero(labels == label), label),
    )
    dimension = "2D" if space == "tsne_2d" else "5D"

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
                plt.get_cmap("turbo")(
                    np.linspace(0, 1, len(cluster_labels) - 2)
                )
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

    title = (
        "t-SNE 2D clusters"
        if dimension == "2D"
        else "t-SNE 5D clusters on 2D t-SNE layout"
    )
    ax.set_title(
        f"{title}: min_samples={min_samples}, eps={eps:g}\n"
        f"{len(cluster_labels)} clusters, {int(noise.sum())} noise"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    return len(cluster_labels), int(noise.sum())


def print_cluster_composition(spaces, clusterizations, y):
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional.")

    classes = sorted(np.unique(y))
    for space, coords in spaces.items():
        Xv = validate_features(coords)
        if len(y) != len(Xv):
            raise ValueError("y must have one class label for each row in X.")
        labels, eps = clusterizations[space]
        cluster_ids = sorted(label for label in np.unique(labels) if label != -1)
        row_ids = cluster_ids + ([-1] if np.any(labels == -1) else [])
        counts = pd.crosstab(
            pd.Series(labels, name="cluster"),
            pd.Series(y, name="class"),
        ).reindex(index=row_ids, columns=classes, fill_value=0)
        row_names = [
            f"cluster {label}" if label != -1 else "noise (-1)"
            for label in row_ids
        ]
        counts.index = row_names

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
            f"\n{space}: min_samples={MIN_SAMPLES}, eps={eps:g}; "
            f"{len(cluster_ids)} clusters, {int(np.sum(labels == -1))} noise"
        )
        print(
            "\nCell format: count - class composition within cluster (%) - "
            "share of class in cluster (%):"
        )
        print(combined.to_string())


def main():
    X, y = load_B()
    Xv = validate_features(X.to_numpy())
    spaces = {
        "tsne_2d": tsne_space(Xv, 2),
        "tsne_5d": tsne_space(Xv, N_COMP),
    }

    clusterizations = {}
    for name, data in spaces.items():
        eps, _ = estimate_knee_eps(data, MIN_SAMPLES)
        labels = DBSCANModel(eps=eps, min_samples=MIN_SAMPLES).fit_predict(data)
        clusterizations[name] = (labels, eps)

    fig, axes = plt.subplots(
        1, len(spaces), figsize=(9 * len(spaces), 7), squeeze=False
    )
    for ax, (space, coords) in zip(axes.flat, spaces.items()):
        labels, eps = clusterizations[space]
        plot_coords = spaces["tsne_2d"] if space == "tsne_5d" else coords
        n_clusters, noise_count = plot_clusters(
            ax, plot_coords, labels, space, MIN_SAMPLES, eps
        )
        print(
            f"{space}: {n_clusters} clusters, "
            f"{noise_count} noise points."
        )
    fig.tight_layout()
    output_path = IMG_DIR / "5_dbscan_tsne_clusters_comparison.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved combined plot to {output_path}.")

    print_cluster_composition(spaces, clusterizations, y)


if __name__ == "__main__":
    main()
