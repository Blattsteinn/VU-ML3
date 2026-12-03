"""Bendros funkcijos hierarchinio klasterizavimo eksperimentams."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from common import CSV_DIR, IMG_DIR, REZ_DIR, RANDOM_STATE

# Naudojami tie patys galutiniai parametrai kaip 7_hierarchical_stabilumas.py.
LINKAGE = "average"
METRIC = "euclidean"
K = 2
N_COMP = 5
COLORS = np.array(plt.get_cmap("tab10").colors)


def cluster(Xv, name=""):
    """Atlieka hierarchinį klasterizavimą ir patikrina klasterių skaičių."""
    Z = linkage(Xv, method=LINKAGE, metric=METRIC)
    labels = fcluster(Z, t=K, criterion="maxclust")
    actual_k = len(np.unique(labels))
    if actual_k != K:
        raise ValueError(
            f"{name}: fcluster grąžino {actual_k} klasterius, nors tikėtasi {K}. "
            "Patikrinkite dendrogramą ir K reikšmę."
        )
    return Z, labels


def align_to_reference(reference, labels):
    """Suderina klasterių numerius su originalios erdvės klasterių numeriais."""
    ref_values = np.unique(reference)
    lab_values = np.unique(labels)
    overlap = np.zeros((len(lab_values), len(ref_values)), dtype=int)
    for i, lab in enumerate(lab_values):
        for j, ref in enumerate(ref_values):
            overlap[i, j] = np.sum((labels == lab) & (reference == ref))
    rows, cols = linear_sum_assignment(-overlap)
    mapping = {lab_values[r]: ref_values[c] for r, c in zip(rows, cols)}
    return np.array([mapping[v] for v in labels])


def save_dendrogram(Z, filename, title):
    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=90,
        leaf_font_size=8,
        ax=ax,
    )
    ax.axhline(Z[-K, 2], color="black", linestyle="--", linewidth=1,
               label=f"orientacinė riba k={K}")
    ax.set_title(title)
    ax.set_xlabel("Sujungti objektai / klasteriai")
    ax.set_ylabel("Jungimo atstumas")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR / filename, dpi=180)
    plt.close(fig)


def save_profiles(X, y, labels, prefix):
    df = X.copy()
    df["cluster"] = labels
    df["class"] = np.asarray(y)
    sizes = df["cluster"].value_counts().sort_index()
    class_share = pd.crosstab(df["cluster"], df["class"], normalize="index") * 100
    means = df.groupby("cluster")[X.columns].mean()
    medians = df.groupby("cluster")[X.columns].median()
    sizes.rename("n").to_csv(REZ_DIR / f"{prefix}_klasteriu_dydziai.csv")
    class_share.to_csv(REZ_DIR / f"{prefix}_klasiu_pasiskirstymas.csv", float_format="%.3f")
    means.to_csv(REZ_DIR / f"{prefix}_pozymiu_vidurkiai.csv", float_format="%.5f")
    medians.to_csv(REZ_DIR / f"{prefix}_pozymiu_medianos.csv", float_format="%.5f")
    print(f"\n{prefix}: klasterių dydžiai")
    print(sizes.to_string())
    print("Klasių pasiskirstymas klasteriuose, %:")
    print(class_share.round(1).to_string())
    return df


def plot_clusters(coords_2d, labels_by_space, filename, title):
    fig, axes = plt.subplots(1, len(labels_by_space), figsize=(5.4 * len(labels_by_space), 5.0))
    if len(labels_by_space) == 1:
        axes = [axes]
    for ax, (space, labels) in zip(axes, labels_by_space.items()):
        ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=COLORS[labels - 1], s=7, linewidths=0)
        sizes = "/".join(str(n) for n in np.bincount(labels)[1:])
        ax.set_title(f"{space}\nklasterių dydžiai {sizes}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [
        Line2D([], [], marker="o", linestyle="", color=COLORS[i], label=f"{i + 1} klasteris")
        for i in range(K)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=K, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(IMG_DIR / filename, dpi=180)
    plt.close(fig)


def cached_coords(name, shape):
    """Skaito jau sugeneruotas koordinates is csv/ (jei forma tinka)."""
    path = CSV_DIR / name
    if path.exists():
        coords = pd.read_csv(path).to_numpy()
        if coords.shape == shape:
            return coords
    return None


def pca_spaces(X):
    coords = cached_coords("5_pca_5d.csv", (len(X), N_COMP))
    if coords is None:
        coords = PCA(n_components=N_COMP).fit_transform(X.to_numpy())
        pd.DataFrame(coords, columns=[f"PC{i+1}" for i in range(N_COMP)]).to_csv(
            REZ_DIR / "5_pca_5d.csv", index=False)
    return coords


def tsne_2d(Xv):
    coords = cached_coords("4_tsne_2d.csv", (len(Xv), 2))
    if coords is not None:
        return coords
    print("Skaičiuojamas t-SNE 2D...")
    coords = TSNE(n_components=2, perplexity=30, init="pca", random_state=RANDOM_STATE).fit_transform(Xv)
    pd.DataFrame(coords, columns=["tsne1", "tsne2"]).to_csv(REZ_DIR / "4_tsne_2d.csv", index=False)
    return coords


def tsne_5d(Xv):
    coords = cached_coords("5_tsne_5d.csv", (len(Xv), N_COMP))
    if coords is not None:
        return coords
    print("Skaičiuojamas t-SNE 5D (method='exact'); tai gali užtrukti...")
    coords = TSNE(
        n_components=N_COMP,
        perplexity=30,
        init="pca",
        method="exact",
        random_state=RANDOM_STATE,
    ).fit_transform(Xv)
    pd.DataFrame(coords, columns=[f"tsne{i+1}" for i in range(N_COMP)]).to_csv(
        REZ_DIR / "5_tsne_5d.csv", index=False)
    return coords
