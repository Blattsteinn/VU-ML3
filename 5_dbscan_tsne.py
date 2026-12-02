import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.cluster import DBSCAN as DBSCANModel
from sklearn.manifold import TSNE

from DBSCAN import original_reference_labels, run_experiments, validate_features
from common import CSV_DIR, IMG_DIR, RANDOM_STATE, load_B

N_COMP = 5
PLOT_CONFIGS = (
    ("tsne_2d", 3, 1.127),
    ("tsne_5d", 3, 0.768),
    ("tsne_5d", 9, 2.115),
)
COMPOSITION_CONFIGS = PLOT_CONFIGS


def tsne_space(Xv, n_components):
    path = CSV_DIR / f"5_tsne_{n_components}d.csv"
    if path.exists():
        coords = pd.read_csv(path).to_numpy(dtype=float)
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


def plot_clusters(coords, labels, space, min_samples, eps):
    noise = labels == -1
    cluster_labels = sorted(
        np.unique(labels[~noise]),
        key=lambda label: (-np.count_nonzero(labels == label), label),
    )
    dimension = "2D" if space == "tsne_2d" else "5D"

    fig, ax = plt.subplots(figsize=(9, 7))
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

    ax.set_title(
        f"t-SNE {dimension}: min_samples={min_samples}, eps={eps:g}\n"
        f"{len(cluster_labels)} clusters, {int(noise.sum())} noise"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    output_path = IMG_DIR / (
        f"5_dbscan_{space}_ms{min_samples}_eps_{eps:.3f}.png"
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path, len(cluster_labels), int(noise.sum())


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
    Xv = validate_features(X.to_numpy())
    reference_labels = original_reference_labels(Xv)
    spaces = {
        "tsne_2d": tsne_space(Xv, 2),
        "tsne_5d": tsne_space(Xv, N_COMP),
    }

    for name, data in spaces.items():
        results, labels, _ = run_experiments(data, reference_labels)
        results.to_csv(CSV_DIR / f"5_dbscan_{name}_experiments.csv", index=False)
        labels.to_csv(CSV_DIR / f"5_dbscan_{name}_labels.csv", index=False)
        print(
            f"Saved {name} experiments and labels "
            f"({len(results)} parameter pairs)."
        )

    for space, min_samples, eps in PLOT_CONFIGS:
        labels = DBSCANModel(eps=eps, min_samples=min_samples).fit_predict(
            spaces[space]
        )
        output_path, n_clusters, noise_count = plot_clusters(
            spaces[space], labels, space, min_samples, eps
        )
        print(
            f"Saved {output_path}: {n_clusters} clusters, "
            f"{noise_count} noise points."
        )

    print_cluster_composition(spaces, y)


if __name__ == "__main__":
    main()
