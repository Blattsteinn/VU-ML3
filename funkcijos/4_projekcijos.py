import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CSV_DIR, REZ_DIR, IMG_DIR, RANDOM_STATE, load_B

K = 2
INITS = ["random_coords", "random_partition"]
CHOSEN = ("random_partition", RANDOM_STATE)
CLUSTER_COLORS = np.array(plt.get_cmap("tab10").colors)[:K]
CLASS_COLORS = plt.get_cmap("Dark2").colors


def rank_labels(labels):
    order = np.argsort(-np.bincount(labels, minlength=K))
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return mapping[labels]


def fmt(value, digits):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def plot_classes(ax, coords, y):
    for i, cls in enumerate(sorted(y.unique())):
        mask = (y == cls).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], s=3, linewidths=0,
                   color=CLASS_COLORS[i % len(CLASS_COLORS)], label=cls)
    ax.legend(markerscale=4, fontsize=7, loc="best", frameon=False)
    ax.set_title("Tikrosios klasės", fontsize=9)


def plot_init(init, results, labels, coords, y):
    runs = results[results["init"] == init].reset_index(drop=True)
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    axes = axes.ravel()
    for ax, (_, row) in zip(axes, runs.iterrows()):
        seed = int(row["random_state"])
        run_labels = rank_labels(labels[f"{init}_{seed}"].to_numpy())
        ax.scatter(coords[:, 0], coords[:, 1], c=CLUSTER_COLORS[run_labels], s=3, linewidths=0)
        chosen = (init, seed) == CHOSEN
        ax.set_title(
            f"random_state = {seed}{' (pasirinktas)' if chosen else ''}\n"
            f"E = {fmt(row['E'], 0)}, siluetas = {fmt(row['silhouette'], 3)}\n"
            f"dydžiai {row['sizes']}",
            fontsize=9, fontweight="bold" if chosen else "normal",
        )
        if chosen:
            for spine in ax.spines.values():
                spine.set_linewidth(2.5)
    plot_classes(axes[len(runs)], coords, y)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(runs) + 1:]:
        ax.axis("off")
    fig.suptitle(f"k-means ($k = {K}$, {init}) paleidimai t-SNE 2D projekcijoje", fontsize=13)
    fig.tight_layout()
    path = IMG_DIR / f"4_kmeans_priedas_{init}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    _, y = load_B()
    results = pd.read_csv(CSV_DIR / "4_kmeans_experiments.csv")
    labels = pd.read_csv(CSV_DIR / "4_kmeans_all_labels.csv")
    coords = pd.read_csv(CSV_DIR / "4_tsne_2d.csv").to_numpy()

    for init in INITS:
        path = plot_init(init, results, labels, coords, y)
        print(f"Issaugota: {path.name}")


if __name__ == "__main__":
    main()