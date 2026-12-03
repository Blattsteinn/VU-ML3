"""Lab scripts. Usage: python main.py all | <skyrius> | <skriptas> [...]"""

# ======================================================================
# funkcijos/common.py (shared constants and loaders, used by every script)
# ======================================================================
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "csv"
IMG_DIR = ROOT / "img"
REZ_DIR = ROOT / "rezultatai"  # visi sugeneruoti .csv rezultatai
IMG_DIR.mkdir(exist_ok=True)
REZ_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
CLASS_COL = "class"

N_SAMPLES = 10
SAMPLE_FRAC = 0.8
SAMPLES_FILE = CSV_DIR / "7_imtys.csv"  # skaitoma (csv/ tik skaitymui)
NEW_SAMPLES_FILE = REZ_DIR / "7_imtys.csv"  # 7_imciu_generavimas iraso cia

def load_B():
    # Grazinam:
    # X - pozymiu matrica klasterizavimui,
    # Y - klases interpretacijai

    df = pd.read_csv(CSV_DIR / "B_no_outlier.csv")
    y = df[CLASS_COL]
    X = df.drop(columns=CLASS_COL)
    return X, y

def load_B_sample(i):
    X, y = load_B()
    samples = pd.read_csv(SAMPLES_FILE)
    idx = samples.loc[samples["imtis"] == i, "indeksas"].to_numpy()
    return X.loc[idx], y.loc[idx]


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN as DBSCANModel
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.neighbors import NearestNeighbors


EPS_FACTORS = (0.75, 0.9, 1.0, 1.1, 1.25)
EPS_8 = (2.14,2.15,2.176,2.20,2.30)
MIN_SAMPLES_VALUES = (3, 4, 5, 6, 7, 8, 9)
COMPOSITION_PARAMETERS = ((8, 2.176),)
REFERENCE_PARAMETERS = (8, 2.176)
KNEE_PLOT_FILE = IMG_DIR / "DBSCAN_k_distance.png"
TSNE_COORDS_FILE = REZ_DIR / "DBSCAN_tsne_2d.csv"
TSNE_GRID_FILE = IMG_DIR / "DBSCAN_tsne_24_visualizations.png"
COMPOSITION_HEATMAP_FILE = IMG_DIR / "DBSCAN_cluster_composition_heatmap.png"
CLASS_DISTRIBUTION_HEATMAP_FILE = (
    IMG_DIR / "DBSCAN_class_distribution_by_cluster_heatmap.png"
)

# duomenu patikra
def validate_features(Xv):
    Xv = np.asarray(Xv, dtype=float)
    if Xv.ndim != 2 or Xv.shape[0] < 2 or Xv.shape[1] < 1:
        raise ValueError("X must contain at least two rows and one feature.")
    if not np.isfinite(Xv).all():
        raise ValueError("X must contain only finite numeric values.")
    return Xv

# surandamas pasirinktas skaicius artimiausiu kiekvieno objekto kaimynu
# grazinami kiekvieno objekto atstumai iki n-ojo kaimyno, isrikiuoti didejimo tvarka
def k_distances(Xv, min_samples):
    Xv = validate_features(Xv)
    if not 2 <= min_samples <= Xv.shape[0]:
        raise ValueError("min_samples must be between 2 and the number of rows.")
    distances = NearestNeighbors(n_neighbors=min_samples).fit(Xv).kneighbors(Xv)[0]
    return np.sort(distances[:, -1])

# surandamas "kelio" (knee) indeksas
def knee_index(sorted_distances):
    """Return the largest-distance-from-chord index of a sorted k-distance curve."""
    distances = np.asarray(sorted_distances, dtype=float)
    if distances.ndim != 1 or distances.size < 2:
        raise ValueError("At least two sorted k-distances are required.")
    if not np.isfinite(distances).all():
        raise ValueError("Distances must be finite.")

    distance_range = distances[-1] - distances[0]
    if distance_range == 0:
        return distances.size - 1

    x = np.linspace(0.0, 1.0, distances.size)
    y = (distances - distances[0]) / distance_range
    return int(np.argmax(x - y))

# surandamas "kelias" (knee)
def estimate_knee_eps(Xv, min_samples):
    distances = k_distances(Xv, min_samples)
    eps = float(distances[knee_index(distances)])
    if eps <= 0:
        raise ValueError(
            f"The k-distance curve for min_samples={min_samples} has no positive knee radius."
        )
    return eps, distances

# gauta eps reiksme padauginama is EPS_FACTORS daugikliu, taip gaunant 4 papildomas eps reiksmes, naudojamas testavimui
def eps_values_around_knee(knee_eps, factors=EPS_FACTORS):
    if not np.isfinite(knee_eps) or knee_eps <= 0:
        raise ValueError("knee_eps must be a finite positive value.")
    if not factors or any(not np.isfinite(factor) or factor <= 0 for factor in factors):
        raise ValueError("EPS_FACTORS must contain finite positive values.")
    values = {float(knee_eps * factor) for factor in factors}
    values.add(float(knee_eps))
    return sorted(values)

# gautu reiksmiu su skirtingomis MIN_SAMPLES_VALUES reiksmemis vizualizavimas
def plot_k_distance_curves(curves, output_path=KNEE_PLOT_FILE):
    fig, ax = plt.subplots(figsize=(9, 5))
    for min_samples, (distances, eps) in curves.items():
        ax.plot(
            np.arange(1, len(distances) + 1),
            distances,
            label=f"min_samples={min_samples}, knee eps={eps:.3f}",
        )
        index = knee_index(distances)
        ax.scatter(index + 1, distances[index], s=28)
    ax.set_xlabel("Taškai surikiuoti pagal k-atstumą")
    ax.set_ylabel("Atstumas iki k-ojo kaimyno")
    ax.set_title("DBSCAN k-ojo kaimyno grafikai ir optimalūs eps")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

# metrikos
def clustering_metrics(Xv, labels):
    non_noise = labels != -1
    clustered_labels = labels[non_noise]
    clustered_features = Xv[non_noise]
    clusters = np.unique(clustered_labels)
    cluster_count = len(clusters)

    silhouette = np.nan
    calinski_harabasz = np.nan
    davies_bouldin = np.nan
    if 2 <= cluster_count < len(clustered_labels):
        silhouette = silhouette_score(clustered_features, clustered_labels)
        calinski_harabasz = calinski_harabasz_score(clustered_features, clustered_labels)
        davies_bouldin = davies_bouldin_score(clustered_features, clustered_labels)

    noise_count = int((~non_noise).sum())
    return {
        "n_clusters": cluster_count,
        "noise_count": noise_count,
        "noise_pct": 100 * noise_count / len(labels),
        "silhouette": silhouette,
        "calinski_harabasz": calinski_harabasz,
        "davies_bouldin": davies_bouldin,
    }

# visi paleidimai su skirtingomis parametru reiksmemis, isaugomos ju metrikos .csv
def original_reference_labels(Xv):
    Xv = validate_features(Xv)
    min_samples, eps = REFERENCE_PARAMETERS
    return DBSCANModel(eps=eps, min_samples=min_samples).fit_predict(Xv)


def partition_comparison_metrics(labels, reference_labels):
    labels = np.asarray(labels)
    reference_labels = np.asarray(reference_labels)
    if (
        labels.ndim != 1
        or reference_labels.ndim != 1
        or len(labels) != len(reference_labels)
    ):
        raise ValueError("Both label arrays must be 1D and have the same length.")

    contingency = contingency_matrix(reference_labels, labels)
    true_positives = np.sum(contingency * (contingency - 1) // 2)
    reference_cluster_pairs = np.sum(
        contingency.sum(axis=1) * (contingency.sum(axis=1) - 1) // 2
    )
    candidate_cluster_pairs = np.sum(
        contingency.sum(axis=0) * (contingency.sum(axis=0) - 1) // 2
    )
    pair_union = (
        reference_cluster_pairs + candidate_cluster_pairs - true_positives
    )
    jaccard = true_positives / pair_union if pair_union else 1.0

    return {
        "jaccard": float(jaccard),
        "adjusted_rand_index": adjusted_rand_score(reference_labels, labels),
        "normalized_mutual_info": normalized_mutual_info_score(
            reference_labels, labels
        ),
    }


def run_experiments(Xv, reference_labels, min_samples_values=MIN_SAMPLES_VALUES):
    Xv = validate_features(Xv)
    reference_labels = np.asarray(reference_labels)
    if reference_labels.ndim != 1 or len(reference_labels) != len(Xv):
        raise ValueError("reference_labels must contain one label for each row in X.")

    rows = []
    labels_by_run = {}
    curves = {}
    for min_samples in min_samples_values:
        knee_eps, distances = estimate_knee_eps(Xv, min_samples)
        curves[min_samples] = (distances, knee_eps)
        for eps in eps_values_around_knee(knee_eps):
            labels = DBSCANModel(eps=eps, min_samples=min_samples).fit_predict(Xv)
            run_id = f"min_samples_{min_samples}_eps_{eps:.6f}"
            rows.append(
                {
                    "run_id": run_id,
                    "min_samples": min_samples,
                    "eps": eps,
                    "knee_eps": knee_eps,
                    "eps_factor": eps / knee_eps,
                    **clustering_metrics(Xv, labels),
                    **partition_comparison_metrics(labels, reference_labels),
                }
            )
            labels_by_run[run_id] = labels

    return pd.DataFrame(rows), pd.DataFrame(labels_by_run), curves


def run_fixed_eps_experiments(Xv, eps_values, min_samples, reference_labels):
    Xv = validate_features(Xv)
    reference_labels = np.asarray(reference_labels)
    if reference_labels.ndim != 1 or len(reference_labels) != len(Xv):
        raise ValueError("reference_labels must contain one label for each row in X.")
    eps_values = np.asarray(eps_values, dtype=float)
    if not 1 <= min_samples <= len(Xv):
        raise ValueError("min_samples must be between 1 and the number of rows.")
    if eps_values.ndim != 1 or eps_values.size == 0:
        raise ValueError("eps_values must contain at least one value.")
    if not np.isfinite(eps_values).all() or np.any(eps_values <= 0):
        raise ValueError("Every eps value must be finite and positive.")
    if len(np.unique(eps_values)) != len(eps_values):
        raise ValueError("eps_values must not contain duplicates.")

    rows = []
    labels_by_run = {}
    for run_number, eps in enumerate(eps_values, start=1):
        labels = DBSCANModel(eps=float(eps), min_samples=min_samples).fit_predict(Xv)
        run_id = f"eps8_{run_number:02d}_min_samples_{min_samples}_eps_{eps:.6f}"
        rows.append(
            {
                "run_id": run_id,
                "min_samples": min_samples,
                "eps": eps,
                **clustering_metrics(Xv, labels),
                **partition_comparison_metrics(labels, reference_labels),
            }
        )
        labels_by_run[run_id] = labels

    return pd.DataFrame(rows), pd.DataFrame(labels_by_run)


# duomenu pavertimas i t-SNE koordinates
def tsne_coordinates(Xv):
    Xv = validate_features(Xv)
    if (CSV_DIR / TSNE_COORDS_FILE.name).exists():
        coords = pd.read_csv(CSV_DIR / TSNE_COORDS_FILE.name).to_numpy()
        if coords.shape == (len(Xv), 2):
            return coords

    coords = TSNE(
        n_components=2,
        perplexity=min(30, len(Xv) - 1),
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE,
    ).fit_transform(Xv)
    pd.DataFrame(coords, columns=["tsne1", "tsne2"]).to_csv(
        TSNE_COORDS_FILE, index=False
    )
    return coords

# t-SNE vizualizavimas
def draw_tsne_clusters(ax, coords, labels, eps, min_samples, show_legend=True, marker_size=8):
    cluster_labels = sorted(label for label in np.unique(labels) if label != -1)
    colors = plt.get_cmap("tab20")
    for index, label in enumerate(cluster_labels):
        mask = labels == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=marker_size,
            color=colors(index % colors.N),
            label=f"cluster {label} ({mask.sum()})",
            linewidths=0,
        )

    noise = labels == -1
    if noise.any():
        ax.scatter(
            coords[noise, 0],
            coords[noise, 1],
            s=marker_size + 2,
            color="black",
            marker="x",
            label=f"noise ({noise.sum()})",
            linewidths=0.5,
        )
    ax.set_title(
        f"DBSCAN t-SNE projekcija: eps={eps:.4f}, min_samples={min_samples}"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    if show_legend:
        ax.legend(markerscale=2, fontsize=8)


def plot_tsne_clusters(Xv, labels, eps, min_samples, output_path=None):
    """Plot any selected DBSCAN labeling; t-SNE is for visualization, not scoring."""
    Xv = validate_features(Xv)
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(Xv):
        raise ValueError("labels must have one cluster label for each row in X.")

    coords = tsne_coordinates(Xv)
    output_path = output_path or IMG_DIR / (
        f"DBSCAN_tsne_eps_{eps:.4f}_min_samples_{min_samples}.png"
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    draw_tsne_clusters(ax, coords, labels, eps, min_samples)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_tsne_grid(Xv, results, labels_by_run, output_path=TSNE_GRID_FILE):
    Xv = validate_features(Xv)
    if not {"run_id", "eps", "min_samples", "n_clusters", "noise_count"}.issubset(
        results.columns
    ):
        raise ValueError("results is missing required DBSCAN run metadata.")
    selected_results = results.loc[results["n_clusters"] > 1]
    if selected_results.empty:
        raise ValueError("No DBSCAN runs with more than one cluster are available.")
    if len(selected_results) > 24:
        raise ValueError("The 6-by-4 t-SNE grid can display at most 24 runs.")

    coords = tsne_coordinates(Xv)
    fig, axes = plt.subplots(6, 4, figsize=(20, 22), sharex=True, sharey=True)
    flat_axes = axes.ravel()
    for index, row in enumerate(selected_results.itertuples(index=False)):
        if row.run_id not in labels_by_run:
            raise ValueError(f"No labels found for DBSCAN run {row.run_id!r}.")
        labels = labels_by_run[row.run_id].to_numpy()
        if labels.ndim != 1 or len(labels) != len(Xv):
            raise ValueError(
                f"DBSCAN run {row.run_id!r} must have one label per input row."
            )
        ax = flat_axes[index]
        draw_tsne_clusters(
            ax,
            coords,
            labels,
            row.eps,
            row.min_samples,
            show_legend=False,
            marker_size=2,
        )
        ax.set_title(
            f"min_samples={row.min_samples}, eps={row.eps:.4f}\n"
            f"{row.n_clusters} clusters, {row.noise_count} noise",
            fontsize=16,
        )

    for ax in flat_axes[len(selected_results):]:
        ax.set_visible(False)
    fig.suptitle(
        f"DBSCAN t-SNE paleidimai 2D projekcijoje (be n-cluster = 1)",
        fontsize=20,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=0.8, w_pad=0.4)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_cluster_composition_heatmap(
    Xv,
    y,
    parameter_pairs=COMPOSITION_PARAMETERS,
    output_path=None,
    normalize_by="cluster",
):
    Xv = validate_features(Xv)
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(Xv):
        raise ValueError("y must have one class label for each row in X.")
    if not parameter_pairs:
        raise ValueError("At least one DBSCAN parameter pair is required.")
    if normalize_by not in {"cluster", "class"}:
        raise ValueError("normalize_by must be either 'cluster' or 'class'.")

    if output_path is None:
        output_path = (
            COMPOSITION_HEATMAP_FILE
            if normalize_by == "cluster"
            else CLASS_DISTRIBUTION_HEATMAP_FILE
        )
    classes = sorted(np.unique(y))
    column_count = min(2, len(parameter_pairs))
    row_count = int(np.ceil(len(parameter_pairs) / column_count))
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(8.5 * column_count, 6 * row_count),
        squeeze=False,
        constrained_layout=True,
    )
    flat_axes = axes.ravel()
    image = None
    for ax, (min_samples, eps) in zip(flat_axes, parameter_pairs):
        labels = DBSCANModel(eps=eps, min_samples=min_samples).fit_predict(Xv)
        cluster_ids = sorted(label for label in np.unique(labels) if label != -1)
        row_ids = cluster_ids + ([-1] if np.any(labels == -1) else [])
        counts = pd.crosstab(
            pd.Series(labels, name="cluster"),
            pd.Series(y, name="class"),
        ).reindex(index=row_ids, columns=classes, fill_value=0)
        if normalize_by == "cluster":
            percentages = counts.div(counts.sum(axis=1), axis=0).mul(100)
        else:
            percentages = counts.div(counts.sum(axis=0), axis=1).mul(100)

        image = ax.imshow(
            percentages.to_numpy(), cmap="YlGnBu", vmin=0, vmax=100, aspect="auto"
        )
        row_names = [
            f"cluster {label} (n={int(counts.loc[label].sum())})"
            if label != -1
            else f"noise (n={int(counts.loc[label].sum())})"
            for label in row_ids
        ]
        ax.set_yticks(np.arange(len(row_names)))
        ax.set_yticklabels(row_names)
        ax.set_xticks(np.arange(len(classes)))
        ax.set_xticklabels(classes, rotation=40, ha="right")
        ax.set_title(
            f"min_samples={min_samples}, eps={eps:g} "
            f"({len(cluster_ids)} clusters, {(labels == -1).sum()} noise)"
        )
        ax.set_xlabel("Class")
        ax.set_ylabel("DBSCAN cluster")

        for row_index in range(len(row_ids)):
            for column_index in range(len(classes)):
                value = percentages.iloc[row_index, column_index]
                ax.text(
                    column_index,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="white" if value >= 60 else "black",
                )

    for ax in flat_axes[len(parameter_pairs):]:
        ax.set_visible(False)
    fig.colorbar(
        image,
        ax=flat_axes[:len(parameter_pairs)].tolist(),
        label=(
            "Klasių kompozicija klasteryje (%)"
            if normalize_by == "cluster"
            else "Klasės dalis priskirta klasteriui (%)"
        ),
        shrink=0.85,
    )
    fig.suptitle(
        "DBSCAN klasterių kompozicija pagal klases"
        if normalize_by == "cluster"
        else "Kiekvienos klasės pasiskirstymas tarp DBSCAN klasterių"
    )
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


# funkcijos/DBSCAN.py
def run_DBSCAN():
    X, y = load_B()
    Xv = validate_features(X.to_numpy())
    composition_heatmap = plot_cluster_composition_heatmap(Xv, y)
    class_distribution_heatmap = plot_cluster_composition_heatmap(
        Xv, y, normalize_by="class"
    )

    reference_labels = original_reference_labels(Xv)
    results, labels, curves = run_experiments(Xv, reference_labels)
    plot_k_distance_curves(curves)
    results.to_csv(REZ_DIR / "DBSCAN_experiments.csv", index=False)
    labels.to_csv(REZ_DIR / "DBSCAN_all_labels.csv", index=False)

    eps8_results, eps8_labels = run_fixed_eps_experiments(
        Xv, EPS_8, min_samples=8, reference_labels=reference_labels
    )
    eps8_results.to_csv(REZ_DIR / "DBSCAN_min_samples_8_eps8_experiments.csv", index=False)
    eps8_labels.to_csv(REZ_DIR / "DBSCAN_min_samples_8_eps8_labels.csv", index=False)

    composition_tsne_plots = []
    for min_samples, eps in COMPOSITION_PARAMETERS:
        composition_labels = DBSCANModel(
            eps=eps, min_samples=min_samples
        ).fit_predict(Xv)
        output_path = IMG_DIR / (
            f"DBSCAN_tsne_min_samples_{min_samples}_eps_{eps:.4f}.png"
        )
        composition_tsne_plots.append(
            plot_tsne_clusters(
                Xv,
                composition_labels,
                eps,
                min_samples,
                output_path=output_path,
            )
        )

    tsne_grid_plot = plot_tsne_grid(Xv, results, labels)

    print("Estimated eps knees by min_samples:")
    print(
        pd.DataFrame(
            [
                {"min_samples": min_samples, "knee_eps": eps}
                for min_samples, (_, eps) in curves.items()
            ]
        ).to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print()
    print("Parameter sweep (silhouette/CH/DB are calculated without noise points):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print()
    metric_columns = [
        "n_clusters",
        "noise_pct",
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
    ]
    summary = results.groupby("min_samples")[metric_columns].agg(["mean", "std"])
    print("Metric means and standard deviations by min_samples (across tested eps values):")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print()
    print(f"Saved k-distance plot to {KNEE_PLOT_FILE}")
    print(f"Saved metrics to {REZ_DIR / 'DBSCAN_experiments.csv'}")
    print(f"Saved labels to {REZ_DIR / 'DBSCAN_all_labels.csv'}")
    print(f"Saved cluster composition heatmap to {composition_heatmap}")
    print(f"Saved class distribution heatmap to {class_distribution_heatmap}")
    print(f"Saved {len(composition_tsne_plots)} composition-parameter t-SNE plots:")
    for path in composition_tsne_plots:
        print(path)
    print(f"Saved combined parameter-run t-SNE plot to {tsne_grid_plot}")
    print()
    print("Separate min_samples=8 EPS_8 experiments:")
    print(eps8_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved separate metrics to {REZ_DIR / 'DBSCAN_min_samples_8_eps8_experiments.csv'}")
    print(f"Saved separate labels to {REZ_DIR / 'DBSCAN_min_samples_8_eps8_labels.csv'}")


# funkcijos/hierarchical_common.py (bendros hierarchinio klasterizavimo funkcijos;
# main.py faile pavadinimai su prefiksu HIER_/hier_, kad nesikirstu su kitais)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# Naudojami tie patys galutiniai parametrai kaip 7_hierarchical_stabilumas.py.
HIER_LINKAGE = "average"
HIER_METRIC = "euclidean"
HIER_K = 2
HIER_N_COMP = 5
HIER_COLORS = np.array(plt.get_cmap("tab10").colors)


def hier_cluster(Xv, name=""):
    """Atlieka hierarchinį klasterizavimą ir patikrina klasterių skaičių."""
    Z = linkage(Xv, method=HIER_LINKAGE, metric=HIER_METRIC)
    labels = fcluster(Z, t=HIER_K, criterion="maxclust")
    actual_k = len(np.unique(labels))
    if actual_k != HIER_K:
        raise ValueError(
            f"{name}: fcluster grąžino {actual_k} klasterius, nors tikėtasi {HIER_K}. "
            "Patikrinkite dendrogramą ir HIER_K reikšmę."
        )
    return Z, labels


def hier_align_to_reference(reference, labels):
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


def hier_save_dendrogram(Z, filename, title):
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
    ax.axhline(Z[-HIER_K, 2], color="black", linestyle="--", linewidth=1,
               label=f"orientacinė riba k={HIER_K}")
    ax.set_title(title)
    ax.set_xlabel("Sujungti objektai / klasteriai")
    ax.set_ylabel("Jungimo atstumas")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR / filename, dpi=180)
    plt.close(fig)


def hier_save_profiles(X, y, labels, prefix):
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


def hier_plot_clusters(coords_2d, labels_by_space, filename, title):
    fig, axes = plt.subplots(1, len(labels_by_space), figsize=(5.4 * len(labels_by_space), 5.0))
    if len(labels_by_space) == 1:
        axes = [axes]
    for ax, (space, labels) in zip(axes, labels_by_space.items()):
        ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=HIER_COLORS[labels - 1], s=7, linewidths=0)
        sizes = "/".join(str(n) for n in np.bincount(labels)[1:])
        ax.set_title(f"{space}\nklasterių dydžiai {sizes}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [
        Line2D([], [], marker="o", linestyle="", color=HIER_COLORS[i], label=f"{i + 1} klasteris")
        for i in range(HIER_K)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=HIER_K, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(IMG_DIR / filename, dpi=180)
    plt.close(fig)


def hier_cached_coords(name, shape):
    """Skaito jau sugeneruotas koordinates is csv/ (jei forma tinka)."""
    path = CSV_DIR / name
    if path.exists():
        coords = pd.read_csv(path).to_numpy()
        if coords.shape == shape:
            return coords
    return None


def hier_pca_spaces(X):
    coords = hier_cached_coords("5_pca_5d.csv", (len(X), HIER_N_COMP))
    if coords is None:
        coords = PCA(n_components=HIER_N_COMP).fit_transform(X.to_numpy())
        pd.DataFrame(coords, columns=[f"PC{i+1}" for i in range(HIER_N_COMP)]).to_csv(
            REZ_DIR / "5_pca_5d.csv", index=False)
    return coords


def hier_tsne_2d(Xv):
    coords = hier_cached_coords("4_tsne_2d.csv", (len(Xv), 2))
    if coords is not None:
        return coords
    print("Skaičiuojamas t-SNE 2D...")
    coords = TSNE(n_components=2, perplexity=30, init="pca", random_state=RANDOM_STATE).fit_transform(Xv)
    pd.DataFrame(coords, columns=["tsne1", "tsne2"]).to_csv(REZ_DIR / "4_tsne_2d.csv", index=False)
    return coords


def hier_tsne_5d(Xv):
    coords = hier_cached_coords("5_tsne_5d.csv", (len(Xv), HIER_N_COMP))
    if coords is not None:
        return coords
    print("Skaičiuojamas t-SNE 5D (method='exact'); tai gali užtrukti...")
    coords = TSNE(
        n_components=HIER_N_COMP,
        perplexity=30,
        init="pca",
        method="exact",
        random_state=RANDOM_STATE,
    ).fit_transform(Xv)
    pd.DataFrame(coords, columns=[f"tsne{i+1}" for i in range(HIER_N_COMP)]).to_csv(
        REZ_DIR / "5_tsne_5d.csv", index=False)
    return coords


# funkcijos/2_pca_dispersija.py
def run_2_pca_dispersija():
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA


    COMPONENTS = [4, 5, 6, 7]
    THRESHOLD = 0.90


    def cumulative_variance(X):
        pca = PCA().fit(X)
        return np.cumsum(pca.explained_variance_ratio_)


    def main():
        df_full = pd.read_csv(CSV_DIR / "B.csv")
        X_full = df_full.drop(columns=CLASS_COL)
        X_clean, _ = load_B()

        rows = {
            f"B aibe ({len(X_full)} obj.)": cumulative_variance(X_full),
            f"B aibe be isskirties ({len(X_clean)} obj.)": cumulative_variance(X_clean),
        }

        table = pd.DataFrame(
            {name: [round(cum[c - 1] * 100, 1) for c in COMPONENTS] for name, cum in rows.items()},
            index=COMPONENTS,
        ).T
        table.columns.name = "Komponenciu sk."

        print("PCA kumuliatyvi paaiskintos dispersijos dalis, %")
        print(table.to_string())
        print()

        for name, cum in rows.items():
            n = int(np.argmax(cum >= THRESHOLD)) + 1
            print(f"{name}: {int(THRESHOLD * 100)} % riba pasiekiama ties {n} komponentemis ({cum[n - 1] * 100:.1f} %)")


    main()


# funkcijos/3_aprasamoji.py
def run_3_aprasamoji():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans


    K_VALUES = [2, 3, 4, 5, 6]
    K_PLOT_GROUPS = [[2, 3]]
    CLIP = 3.0

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)


    def fit_labels(X, k):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        return pd.Series(model.fit_predict(X), index=X.index, name="cluster")


    def median_profile(X, labels):
        overall = X.median()
        profile = X.groupby(labels).median().sub(overall, axis=1).T
        profile.columns.name = "cluster"
        return profile


    def plot_profiles(ks, profiles, sizes, path):
        fig, axes = plt.subplots(1, len(ks), figsize=(5.5 * len(ks), 7.5),
                                 sharey=True, layout="constrained", squeeze=False)
        axes = axes.ravel()
        for ax, k in zip(axes, ks):
            values = profiles[k].to_numpy()
            im = ax.imshow(np.clip(values, -CLIP, CLIP), cmap="RdBu_r",
                           vmin=-CLIP, vmax=CLIP, aspect="auto")
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    v = values[i, j]
                    ax.text(j, i, f"{v:.1f}".replace(".", ","), ha="center", va="center",
                            fontsize=8, color="white" if abs(v) > 2 else "black")
            ax.set_xticks(range(values.shape[1]),
                          [f"{c}\nn = {sizes[k][c]}" for c in profiles[k].columns])
            ax.set_yticks(range(values.shape[0]), profiles[k].index)
            ax.set_title(f"k = {k}")
            ax.set_xlabel("Klasteris")
        fig.colorbar(im, ax=axes, shrink=0.6,
                     label="Klasterio mediana - bendra mediana (IQR vienetais)")
        fig.suptitle("Klasterių požymių medianų nuokrypiai nuo bendros medianos")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


    def main():
        X, _ = load_B()

        profiles, sizes, rows = {}, {}, []
        for k in K_VALUES:
            labels = fit_labels(X, k)
            profile = median_profile(X, labels)
            profiles[k] = profile
            sizes[k] = labels.value_counts().sort_index().to_dict()

            print("\n" + "=" * 70)
            print(f"k = {k}, klasteriu dydziai: {sizes[k]}")
            print("Medianu nuokrypiai nuo bendros medianos (IQR vienetais)")
            print(profile.round(2))

            long = profile.rename_axis(index="feature").stack().rename("median_diff").reset_index()
            long.insert(0, "k", k)
            rows.append(long)

        csv_path = REZ_DIR / "3_aprasomosios_medianos.csv"
        pd.concat(rows).to_csv(csv_path, index=False)
        print(f"\nIssaugota: {csv_path.name}")
        for ks in K_PLOT_GROUPS:
            img_path = IMG_DIR / f"3_aprasomosios_k{ks[0]}_k{ks[-1]}.png"
            plot_profiles(ks, profiles, sizes, img_path)
            print(f"Issaugota: {img_path.name}")


    main()


# funkcijos/3_cluster_visuals.py
def run_3_cluster_visuals():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.cluster import KMeans


    K_GROUPS = [[2, 3], [4, 5], [6]]

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)


    def fit_labels(X, k):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        return pd.Series(model.fit_predict(X), index=X.index, name="cluster")


    def sizes_table(labels):
        counts = labels.value_counts().sort_index()
        percent = (counts / counts.sum() * 100).round(1)
        return pd.DataFrame({"count": counts, "percent": percent})


    def class_split(labels, y):
        return (pd.crosstab(y, labels, normalize="index") * 100).round(1)


    def plot_group(ks, sizes_by_k, split_by_k):
        fig, axes = plt.subplots(1, len(ks), figsize=(5.5 * len(ks), 4.8), sharey=True, layout="constrained", squeeze = False)
        axes = axes.ravel()
        for ax, k in zip(axes, ks):
            split = split_by_k[k]
            sizes = sizes_by_k[k]
            values = split.to_numpy()
            im = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    v = values[i, j]
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 60 else "black")
            ax.set_xticks(range(len(split.columns)),
                          [f"{c}\nn = {sizes.loc[c, 'count']}" for c in split.columns])
            ax.set_yticks(range(len(split.index)), split.index)
            ax.set_title(f"k = {k}")
            ax.set_xlabel("Klasteris")
        fig.colorbar(im, ax=axes, shrink=0.8, label="Klasės dalis, %")
        fig.suptitle("Klasių pasiskirstymas k-means klasteriuose, %")
        path = IMG_DIR / f"3_section_class_split_k{ks[0]}_k{ks[-1]}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Issaugota: {path.name}")


    def main():
        X, y = load_B()
        ks = [k for group in K_GROUPS for k in group]

        sizes_by_k, split_by_k = {}, {}
        sizes_rows, split_rows = [], []

        for k in ks:
            labels = fit_labels(X, k)
            sizes = sizes_table(labels)
            split = class_split(labels, y)
            sizes_by_k[k] = sizes
            split_by_k[k] = split

            print("\n" + "=" * 70)
            print(f"k = {k}")
            print("=" * 70)
            print("\nKlasteriu dydziai:")
            print(sizes.rename(columns={"count": "kiekis", "percent": "proc"}).rename_axis("klasteris"))
            print("\nKlasiu pasiskirstymas k-means klasteriuose, %")
            print(split.rename_axis(index="klase", columns="klasteris"))

            sizes_rows.append(sizes.reset_index().assign(k=k)[["k", "cluster", "count", "percent"]])
            long = split.rename_axis(index="class", columns="cluster").stack().rename("percent").reset_index()
            long.insert(0, "k", k)
            split_rows.append(long)

        pd.concat(sizes_rows).to_csv(REZ_DIR / "3_section_class_split_sizes.csv", index=False)
        pd.concat(split_rows).to_csv(REZ_DIR / "3_section_class_split.csv", index=False)
        print("\nIssaugota: 3_section_class_split_sizes.csv ir 3_section_class_split.csv")

        for group in K_GROUPS:
            plot_group(group, sizes_by_k, split_by_k)


    main()


# funkcijos/3_elbow.py
def run_3_elbow():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.cluster import KMeans


    K_RANGE = range(1, 11)


    def elbow(X, k_range=K_RANGE):
        rows = []
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
            rows.append({"k": k, "var_k": km.inertia_})
        df = pd.DataFrame(rows)
        df["decrease"] = -df["var_k"].diff()
        return df


    def plot_elbow(df, path):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(df["k"], df["var_k"], marker="o")
        for k, v in zip(df["k"], df["var_k"]):
            ax.annotate(f"{v:.0f}", (k, v), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xticks(df["k"])
        ax.set_xlabel("Klasterių skaičius k")
        ax.set_ylabel("var(k)")
        ax.set_title("Elbow metodas (k-means, B aibė)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


    def main():
        X, _ = load_B()
        df = elbow(X.to_numpy())
        print(df.rename(columns={"decrease": "sumazejimas"}).to_string(index=False, float_format=lambda v: f"{v:.1f}"))

        csv_path = REZ_DIR / "3_section_elbow.csv"
        df.to_csv(csv_path, index=False)
        img_path = IMG_DIR / "3_section_elbow.png"
        plot_elbow(df, img_path)
        print(f"Lentele: {csv_path.name}")
        print(f"Grafikas: {img_path.name}")


    main()


# funkcijos/3_silhoutte.py
def run_3_silhoutte():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_samples, silhouette_score


    K_RANGE = range(2, 11)
    K_CHOSEN = 2


    def fit_kmeans(X, k):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        return model.fit_predict(X)


    def average_silhouettes(X):
        rows = []
        for k in K_RANGE:
            labels = fit_kmeans(X, k)
            rows.append({"k": k, "avg_silhouette": silhouette_score(X, labels)})
        return pd.DataFrame(rows)


    def plot_average(results):
        best_k = int(results.loc[results["avg_silhouette"].idxmax(), "k"])

        ks = [1] + results["k"].tolist()
        scores = [0.0] + results["avg_silhouette"].tolist()

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(ks, scores, marker="o", color="steelblue")
        ax.axvline(best_k, linestyle="--", color="steelblue")
        fig.suptitle("Optimalus klasterių skaičius", x=0.125, ha="left", fontsize=14)
        ax.set_title("Vidutinio silueto metodas (k-means, B aibė)", loc="left", fontsize=11)
        ax.set_xlabel("Klasterių skaičius k")
        ax.set_ylabel("Vidutinis siluetas")
        ax.set_xticks(ks)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(IMG_DIR / "3_section_silhouette_average.png", dpi=150)
        plt.close(fig)
        return best_k


    def plot_samples(X, k):
        labels = fit_kmeans(X, k)
        values = silhouette_samples(X, labels)
        avg = values.mean()

        fig, ax = plt.subplots(figsize=(8, 5))
        y_lower = 10
        for c in range(k):
            cluster_values = np.sort(values[labels == c])
            y_upper = y_lower + len(cluster_values)
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_values,
                             alpha=0.7, label=f"Klasteris {c} (n = {len(cluster_values)})")
            y_lower = y_upper + 10
        ax.axvline(avg, linestyle="--", color="red", label=f"Vidurkis = {avg:.3f}")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Objektų siluetai (k-means, k = {k}, B aibė)")
        ax.set_xlabel("Siluetas S_i")
        ax.set_ylabel("Objektai, surikiuoti klasteriuose")
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3, axis="x")
        fig.tight_layout()
        fig.savefig(IMG_DIR / f"3_section_silhouette_k{k}.png", dpi=150)
        plt.close(fig)

        print(f"\nSiluetas pagal klasteri, k = {k}")
        for c in range(k):
            cluster_values = values[labels == c]
            negative = (cluster_values < 0).mean() * 100
            print(f"Klasteris {c}: n = {len(cluster_values)}, "
                  f"vidurkis = {cluster_values.mean():.3f}, neigiami = {negative:.1f}%")
        print(f"Visi objektai: vidurkis = {avg:.3f}, neigiami = {(values < 0).mean() * 100:.1f}%")


    def main():
        X, _ = load_B()

        results = average_silhouettes(X)
        print("Vidutinis siluetas pagal k")
        print(results.rename(columns={"avg_silhouette": "vid_siluetas"}).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        best_k = plot_average(results)
        print(f"\nGeriausias k pagal vidutini silueta: {best_k}")

        plot_samples(X, K_CHOSEN)


    main()


# funkcijos/4_hierarchical_parametru_tyrimas.py
def run_4_hierarchical_parametru_tyrimas():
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


    main()


# funkcijos/4_hierarchical_interpretacija.py
def run_4_hierarchical_interpretacija():
    """Hierarchinio klasterizavimo (average, euclidean) klasteriu interpretacija skirtingiems k."""
    import pandas as pd
    from scipy.cluster.hierarchy import linkage, fcluster


    K_VALUES = [2, 3, 4, 6]


    def main():
        X, y = load_B()
        Z = linkage(X.to_numpy(), method="average", metric="euclidean")

        for k in K_VALUES:
            print(f"\n{'=' * 50}")
            print(f"KLASTERIZAVIMAS: k = {k}")
            print("=" * 50)

            labels = fcluster(Z, t=k, criterion="maxclust")
            df = X.copy()
            df["cluster"] = labels
            df["class"] = y

            print("\nKLASTERIŲ DYDŽIAI:")
            print(df["cluster"].value_counts().sort_index())

            print("\nTIKRŲJŲ KLASIŲ PASISKIRSTYMAS (%):")
            class_distribution = pd.crosstab(df["cluster"], df["class"], normalize="index") * 100
            print(class_distribution.round(2))

            print("\nPOŽYMIŲ VIDURKIAI PAGAL KLASTERĮ:")
            means = df.groupby("cluster")[X.columns].mean()
            print(means.round(2))

            class_distribution.to_csv(REZ_DIR / f"4_hierarchical_k{k}_klasiu_pasiskirstymas.csv")
            means.to_csv(REZ_DIR / f"4_hierarchical_k{k}_pozymiu_vidurkiai.csv")
            df.to_csv(REZ_DIR / f"4_hierarchical_k{k}_priskirti_klasteriai.csv", index=False)

        print("\nVISI REZULTATAI IŠSAUGOTI!")


    main()


# funkcijos/4_kmeans_full.py
def run_4_kmeans_full():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        adjusted_rand_score,
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )


    K = 2
    INITS = ["random_coords", "random_partition"]
    SEEDS = list(range(10)) + [RANDOM_STATE]
    MAX_ITER = 300
    PRINT_COLUMNS = {
        "init": "inicializacija",
        "n_iter": "iteracijos",
        "init_redraws": "pakart_inicializacijos",
        "silhouette": "siluetas",
        "calinski_harabasz": "CH",
        "davies_bouldin": "DB",
        "sizes": "dydziai",
        "partition_id": "suskirstymas",
    }
    PRINT_SUMMARY = {
        "E_min": "E_min",
        "E_median": "E_mediana",
        "E_max": "E_maks",
        "silhouette_median": "siluetas_mediana",
        "silhouette_min": "siluetas_min",
        "silhouette_max": "siluetas_maks",
        "calinski_harabasz_median": "CH_mediana",
        "davies_bouldin_median": "DB_mediana",
        "n_iter_median": "iteraciju_mediana",
        "distinct_partitions": "skirtingu_suskirstymu",
        "init_redraws": "pakart_inicializaciju",
    }


    def assign(Xv, centers):
        distances = ((Xv[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)


    def update_centers(Xv, labels, centers):
        new_centers = centers.copy()
        for l in range(K):
            members = Xv[labels == l]
            if len(members) > 0:
                new_centers[l] = members.mean(axis=0)
        return new_centers


    def squared_error(Xv, labels, centers):
        return float(((Xv - centers[labels]) ** 2).sum())


    def initial_centers(Xv, init, rng):
        redraws = 0
        while True:
            if init == "random_coords":
                centers = rng.uniform(Xv.min(axis=0), Xv.max(axis=0), size=(K, Xv.shape[1]))
                labels = assign(Xv, centers)
            else:
                labels = rng.integers(0, K, size=Xv.shape[0])
                centers = None
            if len(np.unique(labels)) == K:
                break
            redraws += 1
        if centers is None:
            centers = update_centers(Xv, labels, np.zeros((K, Xv.shape[1])))
        return centers, redraws


    def kmeans(Xv, init, seed):
        rng = np.random.default_rng(seed)
        centers, redraws = initial_centers(Xv, init, rng)
        labels = None
        errors = []
        for iteration in range(1, MAX_ITER + 1):
            new_labels = assign(Xv, centers)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            centers = update_centers(Xv, labels, centers)
            errors.append(squared_error(Xv, labels, centers))
        return labels, errors[-1], iteration, redraws


    def partition_ids(labels_list):
        reps = []
        ids = []
        for labels in labels_list:
            found = None
            for i, rep in enumerate(reps):
                if adjusted_rand_score(rep, labels) > 0.9999:
                    found = i
                    break
            if found is None:
                reps.append(labels)
                found = len(reps) - 1
            ids.append(found)
        return ids


    def run_all(Xv):
        rows = []
        labels_by_run = {}
        for init in INITS:
            for seed in SEEDS:
                labels, error, n_iter, redraws = kmeans(Xv, init, seed)
                sizes = np.sort(np.bincount(labels, minlength=K))[::-1]
                rows.append(
                    {
                        "init": init,
                        "random_state": seed,
                        "E": error,
                        "n_iter": n_iter,
                        "init_redraws": redraws,
                        "silhouette": silhouette_score(Xv, labels),
                        "calinski_harabasz": calinski_harabasz_score(Xv, labels),
                        "davies_bouldin": davies_bouldin_score(Xv, labels),
                        "sizes": "/".join(str(s) for s in sizes),
                    }
                )
                labels_by_run[f"{init}_{seed}"] = labels
        results = pd.DataFrame(rows)
        results["partition_id"] = partition_ids(list(labels_by_run.values()))
        return results, pd.DataFrame(labels_by_run)


    def summarize(results):
        summary = results.groupby("init").agg(
            E_min=("E", "min"),
            E_median=("E", "median"),
            E_max=("E", "max"),
            silhouette_median=("silhouette", "median"),
            silhouette_min=("silhouette", "min"),
            silhouette_max=("silhouette", "max"),
            calinski_harabasz_median=("calinski_harabasz", "median"),
            davies_bouldin_median=("davies_bouldin", "median"),
            n_iter_median=("n_iter", "median"),
            distinct_partitions=("partition_id", "nunique"),
            init_redraws=("init_redraws", "sum"),
        )
        return summary.loc[INITS].T


    def plot_params(results):
        metrics = [
            ("E", "E (kvadratinė paklaida)"),
            ("silhouette", "Silhouette"),
            ("calinski_harabasz", "Calinski-Harabasz"),
            ("davies_bouldin", "Davies-Bouldin"),
        ]
        rng = np.random.default_rng(RANDOM_STATE)
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4.5))
        for ax, (col, title) in zip(axes, metrics):
            data = [results.loc[results["init"] == i, col].to_numpy() for i in INITS]
            ax.boxplot(data, showfliers=False)
            for pos, d in enumerate(data, start=1):
                ax.scatter(pos + rng.uniform(-0.12, 0.12, len(d)), d, s=14, color="black", zorder=3)
            ax.set_xticks(range(1, len(INITS) + 1))
            ax.set_xticklabels(INITS)
            ax.set_title(title)
        fig.suptitle(f"k-means, k={K}: metrikos per {len(SEEDS)} sėklų kiekvienam inicializacijos būdui")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_kmeans_params_boxplot.png", dpi=150)
        plt.close(fig)


    def main():
        X, _ = load_B()
        Xv = X.to_numpy()

        results, labels = run_all(Xv)
        summary = summarize(results)

        results.to_csv(REZ_DIR / "4_kmeans_experiments.csv", index=False)
        labels.to_csv(REZ_DIR / "4_kmeans_all_labels.csv", index=False)
        summary.to_csv(REZ_DIR / "4_kmeans_init_summary.csv")
        plot_params(results)

        print(results.rename(columns=PRINT_COLUMNS).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print()
        print("apibendrinimas pagal inicializacija:")
        print(summary.rename(index=PRINT_SUMMARY).rename_axis(columns="inicializacija").to_string(float_format=lambda v: f"{v:.4f}"))
        print()
        print(f"paleidimu: {len(results)}, skirtingu suskirstymu: {results['partition_id'].nunique()}")


    main()


# funkcijos/4_kmeans_random_coords.py
def run_4_kmeans_random_coords():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from scipy.spatial.distance import pdist
    from sklearn.metrics import silhouette_samples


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


    main()


# funkcijos/4_projekcijos.py
def run_4_projekcijos():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd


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


    main()


# funkcijos/5_kmeans_pca.py
def run_5_kmeans_pca():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.optimize import linear_sum_assignment
    from sklearn.decomposition import PCA


    K = 2
    MAX_ITER = 300
    INIT = "random_partition"
    SEED = RANDOM_STATE
    N_COMP = 5
    TOP_LOADINGS = 3
    COLORS = np.array(plt.get_cmap("tab10").colors)


    def assign(Xv, centers):
        d = ((Xv[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)


    def update_centers(Xv, labels, centers):
        new_centers = centers.copy()
        for l in range(K):
            members = Xv[labels == l]
            if len(members) > 0:
                new_centers[l] = members.mean(axis=0)
        return new_centers


    def squared_error(Xv, labels, centers):
        return float(((Xv - centers[labels]) ** 2).sum())


    def initial_centers(Xv, init, rng):
        redraws = 0
        while True:
            if init == "random_coords":
                centers = rng.uniform(Xv.min(axis=0), Xv.max(axis=0), size=(K, Xv.shape[1]))
                labels = assign(Xv, centers)
            else:
                labels = rng.integers(0, K, size=Xv.shape[0])
                centers = None
            if len(np.unique(labels)) == K:
                break
            redraws += 1
        if centers is None:
            centers = update_centers(Xv, labels, np.zeros((K, Xv.shape[1])))
        return centers, redraws


    def kmeans(Xv, init, seed):
        rng = np.random.default_rng(seed)
        centers, redraws = initial_centers(Xv, init, rng)
        labels = None
        errors = []
        for iteration in range(1, MAX_ITER + 1):
            new_labels = assign(Xv, centers)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            centers = update_centers(Xv, labels, centers)
            errors.append(squared_error(Xv, labels, centers))
        return labels, centers, errors[-1], iteration, redraws


    def rank_labels(labels):
        order = np.argsort(-np.bincount(labels, minlength=K))
        mapping = np.empty_like(order)
        mapping[order] = np.arange(len(order))
        return mapping[labels]


    def pca_space(X):
        pca = PCA(n_components=N_COMP).fit(X.to_numpy())
        coords = pca.transform(X.to_numpy())
        names = [f"PC{i + 1}" for i in range(N_COMP)]
        pd.DataFrame(coords, columns=names).to_csv(REZ_DIR / "5_pca_5d.csv", index=False)
        loadings = pd.DataFrame(pca.components_, index=names, columns=X.columns)
        loadings.to_csv(REZ_DIR / "5_pca_loadings.csv", float_format="%.4f")
        return coords, pca.explained_variance_ratio_, loadings


    def align_to(ref, labels):
        overlap = np.zeros((K, K), dtype=int)
        np.add.at(overlap, (labels, ref), 1)
        rows, cols = linear_sum_assignment(-overlap)
        mapping = np.empty(K, dtype=int)
        mapping[rows] = cols
        return mapping[labels]


    def print_loadings(ratio, loadings):
        print("PCA 5D paaiskinta dispersija:")
        cumulative = np.cumsum(ratio)
        for i, name in enumerate(loadings.index):
            row = loadings.loc[name]
            top = row.reindex(row.abs().sort_values(ascending=False).index)[:TOP_LOADINGS]
            parts = ", ".join(f"{f} ({w:+.2f})" for f, w in top.items())
            print(f"  {name}: {ratio[i] * 100:5.1f} %  suma {cumulative[i] * 100:5.1f} %  svarbiausi pozymiai: {parts}")
        print()


    def plot_grid(coords, labels_by_space, ratio):
        fig, axes = plt.subplots(1, len(labels_by_space), figsize=(5.2 * len(labels_by_space), 5.0))
        for ax, (space, labels) in zip(axes, labels_by_space.items()):
            ax.scatter(coords[:, 0], coords[:, 1], c=COLORS[labels], s=6, linewidths=0)
            sizes = "/".join(str(n) for n in np.bincount(labels, minlength=K))
            ax.set_title(f"{space}\nklasterių dydžiai {sizes}", fontsize=11)
            ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f} %)")
            ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f} %)")
        handles = [
            Line2D([], [], marker="o", linestyle="", color=COLORS[c], label=f"{c} klasteris")
            for c in range(K)
        ]
        fig.legend(handles=handles, loc="lower center", ncol=K, frameon=False)
        fig.suptitle(
            f"k-means (k = {K}, init={INIT}, random_state = {SEED}). PCA 2D projekcija",
            fontsize=13,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        fig.savefig(IMG_DIR / "5_kmeans_pca_5d_2d.png", dpi=150)
        plt.close(fig)


    def seed_check(spaces):
        print(f"{INIT} su random_state 0-9 ir 42, skirtingi rezultatai kiekvienoje erdveje:")
        for space, data in spaces.items():
            results = {}
            for seed in list(range(10)) + [RANDOM_STATE]:
                labels, _, error, _, _ = kmeans(data, INIT, seed)
                key = (round(error, 1), "/".join(str(n) for n in sorted(np.bincount(labels, minlength=K), reverse=True)))
                results.setdefault(key, []).append(seed)
            print(f"  {space}: skirtingu rezultatu {len(results)}")
            for (error, sizes), seeds in sorted(results.items()):
                print(f"    E = {error}  dydziai {sizes}  random_state {seeds}")
        print()


    def main():
        X, y = load_B()
        Xv = X.to_numpy()

        pca_coords, ratio, loadings = pca_space(X)
        print_loadings(ratio, loadings)

        spaces = {
            "Originali (17D)": Xv,
            "PCA 5D": pca_coords,
            "PCA 2D": pca_coords[:, :2],
        }

        labels_by_space = {}
        reference = None
        for space, data in spaces.items():
            labels, _, error, n_iter, redraws = kmeans(data, INIT, SEED)
            if reference is None:
                labels = rank_labels(labels)
                reference = labels
            else:
                labels = align_to(reference, labels)
            labels_by_space[space] = labels
            same = int((labels == reference).sum())
            print(f"{space}: E = {error:.2f}  iteraciju = {n_iter}  pakartotiniu inicializaciju = {redraws}")
            print(f"  klasteriu dydziai: {np.bincount(labels, minlength=K).tolist()}")
            print(f"  sutampa su originalia erdve: {same} is {len(labels)} ({same / len(labels) * 100:.1f} %)")
            share = pd.crosstab(labels, y, normalize="index") * 100
            share.index.name = "klasteris"
            share.columns.name = "klase"
            print("  klasiu dalis klasteriuose, % (eilutes suma 100):")
            print(share.round(1).to_string())
            print()

        seed_check(spaces)

        for space in ["PCA 5D", "PCA 2D"]:
            pc1 = pd.Series(pca_coords[:, 0]).groupby(labels_by_space[space])
            print(f"{space} PC1 pagal klasteri: min {pc1.min().round(2).tolist()}, maks {pc1.max().round(2).tolist()}")

        out = pd.DataFrame(
            {
                "original": labels_by_space["Originali (17D)"],
                "pca_5d": labels_by_space["PCA 5D"],
                "pca_2d": labels_by_space["PCA 2D"],
                "class": y,
            }
        )
        out.to_csv(REZ_DIR / "5_kmeans_labels_pca.csv", index=False)

        plot_grid(pca_coords[:, :2], {s: labels_by_space[s] for s in ["PCA 5D", "PCA 2D"]}, ratio)


    main()


# funkcijos/5_kmeans_tsne.py
def run_5_kmeans_tsne():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.optimize import linear_sum_assignment
    from sklearn.manifold import TSNE


    K = 2
    MAX_ITER = 300
    INIT = "random_partition"
    SEED = RANDOM_STATE
    N_COMP = 5
    COLORS = np.array(plt.get_cmap("tab10").colors)


    def assign(Xv, centers):
        d = ((Xv[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)


    def update_centers(Xv, labels, centers):
        new_centers = centers.copy()
        for l in range(K):
            members = Xv[labels == l]
            if len(members) > 0:
                new_centers[l] = members.mean(axis=0)
        return new_centers


    def squared_error(Xv, labels, centers):
        return float(((Xv - centers[labels]) ** 2).sum())


    def initial_centers(Xv, init, rng):
        redraws = 0
        while True:
            if init == "random_coords":
                centers = rng.uniform(Xv.min(axis=0), Xv.max(axis=0), size=(K, Xv.shape[1]))
                labels = assign(Xv, centers)
            else:
                labels = rng.integers(0, K, size=Xv.shape[0])
                centers = None
            if len(np.unique(labels)) == K:
                break
            redraws += 1
        if centers is None:
            centers = update_centers(Xv, labels, np.zeros((K, Xv.shape[1])))
        return centers, redraws


    def kmeans(Xv, init, seed):
        rng = np.random.default_rng(seed)
        centers, redraws = initial_centers(Xv, init, rng)
        labels = None
        errors = []
        for iteration in range(1, MAX_ITER + 1):
            new_labels = assign(Xv, centers)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            centers = update_centers(Xv, labels, centers)
            errors.append(squared_error(Xv, labels, centers))
        return labels, centers, errors[-1], iteration, redraws


    def rank_labels(labels):
        order = np.argsort(-np.bincount(labels, minlength=K))
        mapping = np.empty_like(order)
        mapping[order] = np.arange(len(order))
        return mapping[labels]


    def tsne_2d(Xv):
        path = REZ_DIR / "4_tsne_2d.csv"
        if (CSV_DIR / path.name).exists():
            coords = pd.read_csv(CSV_DIR / path.name).to_numpy()
            if coords.shape[0] == Xv.shape[0]:
                return coords
        coords = TSNE(n_components=2, perplexity=30, init="pca", random_state=RANDOM_STATE).fit_transform(Xv)
        pd.DataFrame(coords, columns=["tsne1", "tsne2"]).to_csv(path, index=False)
        return coords


    def tsne_space(Xv):
        path = REZ_DIR / "5_tsne_5d.csv"
        if (CSV_DIR / path.name).exists():
            coords = pd.read_csv(CSV_DIR / path.name).to_numpy()
            if coords.shape == (Xv.shape[0], N_COMP):
                return coords
        print("skaiciuojamas t-SNE 5D (method=exact), tai gali uztrukti kelias minutes")
        coords = TSNE(
            n_components=N_COMP,
            perplexity=30,
            init="pca",
            method="exact",
            random_state=RANDOM_STATE,
        ).fit_transform(Xv)
        names = [f"tsne{i + 1}" for i in range(N_COMP)]
        pd.DataFrame(coords, columns=names).to_csv(path, index=False)
        return coords


    def align_to(ref, labels):
        overlap = np.zeros((K, K), dtype=int)
        np.add.at(overlap, (labels, ref), 1)
        rows, cols = linear_sum_assignment(-overlap)
        mapping = np.empty(K, dtype=int)
        mapping[rows] = cols
        return mapping[labels]


    def plot_grid(coords, labels_by_space):
        fig, axes = plt.subplots(1, len(labels_by_space), figsize=(5.2 * len(labels_by_space), 5.0))
        for ax, (space, labels) in zip(axes, labels_by_space.items()):
            ax.scatter(coords[:, 0], coords[:, 1], c=COLORS[labels], s=6, linewidths=0)
            sizes = "/".join(str(n) for n in np.bincount(labels, minlength=K))
            ax.set_title(f"{space}\nklasterių dydžiai {sizes}", fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
        handles = [
            Line2D([], [], marker="o", linestyle="", color=COLORS[c], label=f"{c} klasteris")
            for c in range(K)
        ]
        fig.legend(handles=handles, loc="lower center", ncol=K, frameon=False)
        fig.suptitle(
            f"k-means (k = {K}, init={INIT}, random_state = {SEED}). t-SNE 2D projekcija",
            fontsize=13,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        fig.savefig(IMG_DIR / "5_kmeans_tsne_5d_2d.png", dpi=150)
        plt.close(fig)


    def seed_check(spaces):
        print(f"{INIT} su random_state 0-9 ir 42, skirtingi rezultatai kiekvienoje erdveje:")
        for space, data in spaces.items():
            results = {}
            for seed in list(range(10)) + [RANDOM_STATE]:
                labels, _, error, _, _ = kmeans(data, INIT, seed)
                key = (round(error, 1), "/".join(str(n) for n in sorted(np.bincount(labels, minlength=K), reverse=True)))
                results.setdefault(key, []).append(seed)
            print(f"  {space}: skirtingu rezultatu {len(results)}")
            for (error, sizes), seeds in sorted(results.items()):
                print(f"    E = {error}  dydziai {sizes}  random_state {seeds}")
        print()


    def main():
        X, y = load_B()
        Xv = X.to_numpy()

        tsne_coords = tsne_space(Xv)

        spaces = {
            "Originali (17D)": Xv,
            "t-SNE 5D": tsne_coords,
            "t-SNE 2D": tsne_2d(Xv),
        }

        labels_by_space = {}
        reference = None
        for space, data in spaces.items():
            labels, _, error, n_iter, redraws = kmeans(data, INIT, SEED)
            if reference is None:
                labels = rank_labels(labels)
                reference = labels
            else:
                labels = align_to(reference, labels)
            labels_by_space[space] = labels
            same = int((labels == reference).sum())
            print(f"{space}: E = {error:.2f}  iteraciju = {n_iter}  pakartotiniu inicializaciju = {redraws}")
            print(f"  klasteriu dydziai: {np.bincount(labels, minlength=K).tolist()}")
            print(f"  sutampa su originalia erdve: {same} is {len(labels)} ({same / len(labels) * 100:.1f} %)")
            share = pd.crosstab(labels, y, normalize="index") * 100
            share.index.name = "klasteris"
            share.columns.name = "klase"
            print("  klasiu dalis klasteriuose, % (eilutes suma 100):")
            print(share.round(1).to_string())
            print()

        seed_check(spaces)

        out = pd.DataFrame(
            {
                "original": labels_by_space["Originali (17D)"],
                "tsne_5d": labels_by_space["t-SNE 5D"],
                "tsne_2d": labels_by_space["t-SNE 2D"],
                "class": y,
            }
        )
        out.to_csv(REZ_DIR / "5_kmeans_labels_tsne.csv", index=False)

        plot_grid(tsne_2d(Xv), {s: labels_by_space[s] for s in ["t-SNE 5D", "t-SNE 2D"]})


    main()


# funkcijos/5_kmeans_shared.py
def run_5_kmeans_shared():
    import numpy as np
    import pandas as pd


    K = 2
    SOURCES = {
        "5_kmeans_labels_tsne.csv": ["tsne_5d", "tsne_2d"],
        "5_kmeans_labels_pca.csv": ["pca_5d", "pca_2d"],
    }
    NAMES = {
        "tsne_5d": "t-SNE 5D",
        "tsne_2d": "t-SNE 2D",
        "pca_5d": "PCA 5D",
        "pca_2d": "PCA 2D",
    }


    def overlap_table(original, reduced):
        table = pd.crosstab(original, reduced).reindex(index=range(K), columns=range(K), fill_value=0)
        table.index.name = "originali"
        table.columns.name = "sumazinta"
        return table


    def main():
        rows = []
        for file, columns in SOURCES.items():
            labels = pd.read_csv(CSV_DIR / file)
            for column in columns:
                table = overlap_table(labels["original"], labels[column])
                same = int(np.trace(table.to_numpy()))
                total = int(table.to_numpy().sum())
                pct = same / total * 100
                rows.append({"erdve": NAMES[column], "sutampa": same, "is_viso": total, "sutampa_proc": round(pct, 1)})
                print(f"{NAMES[column]}: su originalia erdve sutampa {same} is {total} objektu ({pct:.1f} %)")
                print("eilutes - originalios erdves klasteriai, stulpeliai - sumazintos erdves klasteriai")
                print(table.to_string())
                moved = labels["original"] != labels[column]
                print(f"objektai, pakeite klasteri ({int(moved.sum())}), pagal klase:")
                print(pd.crosstab(labels.loc[moved, "class"], [labels.loc[moved, "original"], labels.loc[moved, column]]).to_string())
                print()
        summary = pd.DataFrame(rows)
        summary.to_csv(REZ_DIR / "5_kmeans_agreement.csv", index=False)
        print(summary.to_string(index=False))


    main()
    # SVARBU PRIES PALEIDZIANT:
    # NAUDOJAM .csv failus, kuriuos sugeneruoja:
    # 5th_kmeans_tsne.py
    # 5th_kmeans_pca.py


# funkcijos/5_dbscan_pca.py
def run_5_dbscan_pca():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from sklearn.cluster import DBSCAN as DBSCANModel
    from sklearn.decomposition import PCA


    N_COMP = 5
    MIN_SAMPLES = 8


    def pca_space(X):
        Xv = validate_features(X.to_numpy())
        pca = PCA(n_components=N_COMP)
        coords = pca.fit_transform(Xv)
        names = [f"PC{i + 1}" for i in range(N_COMP)]

        pd.DataFrame(coords[:, :2], columns=names[:2]).to_csv(
            REZ_DIR / "5_pca_2d.csv", index=False
        )
        pd.DataFrame(coords, columns=names).to_csv(REZ_DIR / "5_pca_5d.csv", index=False)
        loadings = pd.DataFrame(pca.components_, index=names, columns=X.columns)
        loadings.to_csv(REZ_DIR / "5_pca_loadings.csv", float_format="%.4f")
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
        pca_coords = pca_space(X)
        spaces = {
            "pca_2d": pca_coords[:, :2],
            "pca_5d": pca_coords,
        }

        clusterizations = {}
        for name, data in spaces.items():
            eps, _ = estimate_knee_eps(data, MIN_SAMPLES)
            labels = DBSCANModel(eps=eps, min_samples=MIN_SAMPLES).fit_predict(data)
            clusterizations[name] = (labels, eps)

        fig, axes = plt.subplots(
            1, len(spaces), figsize=(9 * len(spaces), 7), squeeze=False
        )
        for ax, (space, data) in zip(axes.flat, spaces.items()):
            labels, eps = clusterizations[space]
            n_clusters, noise_count = plot_clusters(
                ax, data, labels, space, MIN_SAMPLES, eps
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

        print_cluster_composition(spaces, clusterizations, y)


    main()


# funkcijos/5_dbscan_tsne.py
def run_5_dbscan_tsne():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from sklearn.cluster import DBSCAN as DBSCANModel
    from sklearn.manifold import TSNE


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


    main()


# funkcijos/5_dbscan_shared.py
def run_5_dbscan_shared():
    import numpy as np
    import pandas as pd
    from sklearn.cluster import DBSCAN as DBSCANModel


    REDUCED_SPACES = {
        "tsne_2d": "5_tsne_2d.csv",
        "tsne_5d": "5_tsne_5d.csv",
        "pca_2d": "5_pca_2d.csv",
        "pca_5d": "5_pca_5d.csv",
    }
    NAMES = {
        "tsne_2d": "t-SNE 2D",
        "tsne_5d": "t-SNE 5D",
        "pca_2d": "PCA 2D",
        "pca_5d": "PCA 5D",
    }

    REDUCED_MIN_SAMPLES = 8


    def overlap_table(original, reduced):
        table = pd.crosstab(
            pd.Series(original, name="original"),
            pd.Series(reduced, name="reduced"),
        )
        table.index.name = "originali"
        table.columns.name = "sumazinta"
        return table


    def load_reduced_space(space):
        coords = pd.read_csv(CSV_DIR / REDUCED_SPACES[space]).to_numpy(dtype=float)
        return validate_features(coords)


    def main():
        X, _ = load_B()
        original = original_reference_labels(X.to_numpy())
        original_min_samples, original_eps = REFERENCE_PARAMETERS
        rows = []
        for space in ("tsne_2d", "tsne_5d", "pca_2d", "pca_5d"):
            coords = load_reduced_space(space)
            if len(coords) != len(original):
                raise ValueError(
                    f"{space} coordinates do not match the original row count."
                )

            reduced_eps, _ = estimate_knee_eps(coords, REDUCED_MIN_SAMPLES)
            reduced = DBSCANModel(
                eps=reduced_eps, min_samples=REDUCED_MIN_SAMPLES
            ).fit_predict(coords)
            table = overlap_table(original, reduced)
            metrics = partition_comparison_metrics(reduced, original)
            original_clusters = len(set(original) - {-1})
            reduced_clusters = len(set(reduced) - {-1})
            original_noise = int(np.sum(original == -1))
            reduced_noise = int(np.sum(reduced == -1))
            rows.append(
                {
                    "space": NAMES[space],
                    "original_min_samples": original_min_samples,
                    "original_eps": original_eps,
                    "reduced_min_samples": REDUCED_MIN_SAMPLES,
                    "reduced_eps": reduced_eps,
                    **metrics,
                    "original_clusters": original_clusters,
                    "reduced_clusters": reduced_clusters,
                    "original_noise": original_noise,
                    "reduced_noise": reduced_noise,
                }
            )
            print(
                f"{NAMES[space]} (min_samples={REDUCED_MIN_SAMPLES}, "
                f"knee eps={reduced_eps:g}): "
                f"ARI={metrics['adjusted_rand_index']:.4f}, "
                f"NMI={metrics['normalized_mutual_info']:.4f}, "
                f"Jaccard={metrics['jaccard']:.4f}"
            )
            print(
                f"  clusters: original={original_clusters}, "
                f"reduced={reduced_clusters}; noise points: "
                f"original={original_noise}, reduced={reduced_noise}"
            )
            print(
                "rows are original-space labels, columns are reduced-space labels "
                "(noise is -1)"
            )
            print(table.to_string())
            print()

        summary = pd.DataFrame(rows)
        summary.to_csv(REZ_DIR / "5_dbscan_agreement.csv", index=False)
        print(summary.to_string(index=False))


    main()


# funkcijos/5_hierarchical_pca.py
def run_5_hierarchical_pca():
    """Hierarchinis klasterizavimas originalioje ir PCA sumažintose erdvėse."""
    import numpy as np
    import pandas as pd

    # is hierarchical_common
    K = HIER_K
    LINKAGE = HIER_LINKAGE
    METRIC = HIER_METRIC
    cluster = hier_cluster
    align_to_reference = hier_align_to_reference
    save_dendrogram = hier_save_dendrogram
    save_profiles = hier_save_profiles
    plot_clusters = hier_plot_clusters
    pca_spaces = hier_pca_spaces


    def main():
        X, y = load_B()
        Xv = X.to_numpy()
        pca5 = pca_spaces(X)
        spaces = {
            "Original (17D)": Xv,
            "PCA 5D": pca5,
            "PCA 2D": pca5[:, :2],
        }

        labels_by_space = {}
        reference = None
        for name, data in spaces.items():
            Z, labels = cluster(data, name)
            if reference is None:
                reference = labels.copy()
            else:
                labels = align_to_reference(reference, labels)
            labels_by_space[name] = labels
            safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            save_dendrogram(Z, f"5_hierarchical_pca_{safe}_dendrogram.png",
                            f"Hierarchinė dendrograma: {name} ({LINKAGE}, {METRIC})")
            print(f"\n{name}: k={K}, dydžiai={np.bincount(labels)[1:].tolist()}")
            if name != "Original (17D)":
                same = int((labels == reference).sum())
                print(f"Sutapimas su originaliu suskirstymu: {same}/{len(labels)} ({same/len(labels)*100:.1f} %)")
            save_profiles(X, y, labels, f"5_hierarchical_pca_{safe}")

        out = pd.DataFrame({
            "original": labels_by_space["Original (17D)"],
            "pca_5d": labels_by_space["PCA 5D"],
            "pca_2d": labels_by_space["PCA 2D"],
            "class": y.to_numpy(),
        })
        out.to_csv(REZ_DIR / "5_hierarchical_labels_pca.csv", index=False)
        plot_clusters(
            pca5[:, :2],
            {"PCA 5D": labels_by_space["PCA 5D"], "PCA 2D": labels_by_space["PCA 2D"]},
            "5_hierarchical_pca_klasteriai.png",
            f"Hierarchinis klasterizavimas PCA erdvėse (k={K}, {LINKAGE}, {METRIC}); PCA 2D projekcija",
        )
        print("\nIšsaugota: rezultatai/5_hierarchical_labels_pca.csv ir PCA grafikai.")


    main()


# funkcijos/5_hierarchical_tsne.py
def run_5_hierarchical_tsne():
    """Hierarchinis klasterizavimas originalioje ir t-SNE sumažintose erdvėse."""
    import numpy as np
    import pandas as pd

    # is hierarchical_common
    K = HIER_K
    LINKAGE = HIER_LINKAGE
    METRIC = HIER_METRIC
    cluster = hier_cluster
    align_to_reference = hier_align_to_reference
    save_dendrogram = hier_save_dendrogram
    save_profiles = hier_save_profiles
    plot_clusters = hier_plot_clusters
    tsne_2d = hier_tsne_2d
    tsne_5d = hier_tsne_5d


    def main():
        X, y = load_B()
        Xv = X.to_numpy()
        tsne5 = tsne_5d(Xv)
        tsne2 = tsne_2d(Xv)
        spaces = {
            "Original (17D)": Xv,
            "t-SNE 5D": tsne5,
            "t-SNE 2D": tsne2,
        }

        labels_by_space = {}
        reference = None
        for name, data in spaces.items():
            Z, labels = cluster(data, name)
            if reference is None:
                reference = labels.copy()
            else:
                labels = align_to_reference(reference, labels)
            labels_by_space[name] = labels
            safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            save_dendrogram(Z, f"5_hierarchical_tsne_{safe}_dendrogram.png",
                            f"Hierarchinė dendrograma: {name} ({LINKAGE}, {METRIC})")
            print(f"\n{name}: k={K}, dydžiai={np.bincount(labels)[1:].tolist()}")
            if name != "Original (17D)":
                same = int((labels == reference).sum())
                print(f"Sutapimas su originaliu suskirstymu: {same}/{len(labels)} ({same/len(labels)*100:.1f} %)")
            save_profiles(X, y, labels, f"5_hierarchical_tsne_{safe}")

        out = pd.DataFrame({
            "original": labels_by_space["Original (17D)"],
            "tsne_5d": labels_by_space["t-SNE 5D"],
            "tsne_2d": labels_by_space["t-SNE 2D"],
            "class": y.to_numpy(),
        })
        out.to_csv(REZ_DIR / "5_hierarchical_labels_tsne.csv", index=False)
        plot_clusters(
            tsne2,
            {"t-SNE 5D": labels_by_space["t-SNE 5D"], "t-SNE 2D": labels_by_space["t-SNE 2D"]},
            "5_hierarchical_tsne_klasteriai.png",
            f"Hierarchinis klasterizavimas t-SNE erdvėse (k={K}, {LINKAGE}, {METRIC}); t-SNE 2D projekcija",
        )
        print("\nIšsaugota: rezultatai/5_hierarchical_labels_tsne.csv ir t-SNE grafikai.")


    main()


# funkcijos/5_hierarchical_shared.py
def run_5_hierarchical_shared():
    """Palygina hierarchinio klasterizavimo žymes sumažintose erdvėse su originalia."""
    import numpy as np
    import pandas as pd


    SOURCES = {
        "5_hierarchical_labels_tsne.csv": ["tsne_5d", "tsne_2d"],
        "5_hierarchical_labels_pca.csv": ["pca_5d", "pca_2d"],
    }
    NAMES = {
        "tsne_5d": "t-SNE 5D",
        "tsne_2d": "t-SNE 2D",
        "pca_5d": "PCA 5D",
        "pca_2d": "PCA 2D",
    }


    def main():
        rows = []
        for filename, columns in SOURCES.items():
            labels = pd.read_csv(CSV_DIR / filename)
            for column in columns:
                table = pd.crosstab(labels["original"], labels[column])
                table.index.name = "originalios_erdves_klasteris"
                table.columns.name = "sumazintos_erdves_klasteris"
                same = int(np.trace(table.to_numpy())) if table.shape[0] == table.shape[1] else 0
                total = int(table.to_numpy().sum())
                pct = same / total * 100
                rows.append({"erdve": NAMES[column], "sutampa": same, "is_viso": total,
                             "sutampa_proc": round(pct, 1)})
                print(f"\n{NAMES[column]}: sutampa {same} iš {total} ({pct:.1f} %)")
                print("Eilutės – originalios erdvės klasteriai; stulpeliai – sumažintos erdvės klasteriai")
                print(table.to_string())

        summary = pd.DataFrame(rows)
        summary.to_csv(REZ_DIR / "5_hierarchical_agreement.csv", index=False)
        print("\nSuvestinė:")
        print(summary.to_string(index=False))



    # SVARBU: skaitomi csv/ failai, kuriuos sugeneruoja
    # 5_hierarchical_pca.py ir 5_hierarchical_tsne.py


    main()


# funkcijos/6_kmeans_matai.py
def run_6_kmeans_matai():
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.metrics import (
        adjusted_rand_score,
        calinski_harabasz_score,
        davies_bouldin_score,
        normalized_mutual_info_score,
        silhouette_score,
    )
    from sklearn.metrics.cluster import pair_confusion_matrix


    K = 2
    N_COMP = 5


    def jaccard_pairs(reference, labels):
        c = pair_confusion_matrix(reference, labels)
        return c[1, 1] / (c[1, 1] + c[0, 1] + c[1, 0])


    def load_spaces(X):
        pca = PCA(n_components=N_COMP).fit_transform(X.to_numpy())
        return {
            "Originali (17D)": X.to_numpy(),
            "t-SNE 5D": pd.read_csv(CSV_DIR / "5_tsne_5d.csv").to_numpy(),
            "t-SNE 2D": pd.read_csv(CSV_DIR / "4_tsne_2d.csv").to_numpy(),
            "PCA 5D": pca,
            "PCA 2D": pca[:, :2],
        }


    def load_labels():
        tsne = pd.read_csv(CSV_DIR / "5_kmeans_labels_tsne.csv")
        pca = pd.read_csv(CSV_DIR / "5_kmeans_labels_pca.csv")
        if not (tsne["original"] == pca["original"]).all():
            raise ValueError("original labels differ between 5_kmeans_labels_tsne.csv and 5_kmeans_labels_pca.csv")
        return {
            "Originali (17D)": tsne["original"].to_numpy(),
            "t-SNE 5D": tsne["tsne_5d"].to_numpy(),
            "t-SNE 2D": tsne["tsne_2d"].to_numpy(),
            "PCA 5D": pca["pca_5d"].to_numpy(),
            "PCA 2D": pca["pca_2d"].to_numpy(),
        }


    def build_table(spaces, labels):
        reference = labels["Originali (17D)"]
        rows = []
        for space, coords in spaces.items():
            lab = labels[space]
            if len(lab) != len(coords):
                raise ValueError(f"{space}: {len(lab)} labels but {len(coords)} objects")
            row = {
                "Erdve": space,
                "Algoritmas": "k-means",
                "k": len(set(lab)),
                "Silhouette": round(silhouette_score(coords, lab), 3),
                "CH": round(calinski_harabasz_score(coords, lab), 1),
                "DB": round(davies_bouldin_score(coords, lab), 3),
            }
            if space == "Originali (17D)":
                row.update({"ARI": "atskaita", "NMI": "atskaita", "Jaccard": "atskaita"})
            else:
                row.update({
                    "ARI": round(adjusted_rand_score(reference, lab), 3),
                    "NMI": round(normalized_mutual_info_score(reference, lab), 3),
                    "Jaccard": round(jaccard_pairs(reference, lab), 3),
                })
            rows.append(row)
        return pd.DataFrame(rows)


    def main():
        X, _ = load_B()
        table = build_table(load_spaces(X), load_labels())
        table.to_csv(REZ_DIR / "6_kmeans_metrics.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(table.to_string(index=False))


    main()


# funkcijos/6_hierarchical_matai.py
def run_6_hierarchical_matai():
    """Hierarchinio klasterizavimo vidiniai ir išoriniai matai visose erdvėse."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        adjusted_rand_score,
        calinski_harabasz_score,
        davies_bouldin_score,
        normalized_mutual_info_score,
        silhouette_score,
    )
    from sklearn.metrics.cluster import pair_confusion_matrix

    # is hierarchical_common
    pca_spaces = hier_pca_spaces
    tsne_2d = hier_tsne_2d
    tsne_5d = hier_tsne_5d


    def jaccard_pairs(reference, labels):
        c = pair_confusion_matrix(reference, labels)
        denominator = c[1, 1] + c[0, 1] + c[1, 0]
        return c[1, 1] / denominator if denominator else np.nan


    def main():
        X, _ = load_B()
        Xv = X.to_numpy()
        pca5 = pca_spaces(X)
        tsne5 = tsne_5d(Xv)
        tsne2 = tsne_2d(Xv)
        spaces = {
            "Originali (17D)": Xv,
            "t-SNE 5D": tsne5,
            "t-SNE 2D": tsne2,
            "PCA 5D": pca5,
            "PCA 2D": pca5[:, :2],
        }

        tsne_labels = pd.read_csv(CSV_DIR / "5_hierarchical_labels_tsne.csv")
        pca_labels = pd.read_csv(CSV_DIR / "5_hierarchical_labels_pca.csv")
        if not np.array_equal(tsne_labels["original"].to_numpy(), pca_labels["original"].to_numpy()):
            raise ValueError("Originalios erdvės klasterių žymės PCA ir t-SNE failuose nesutampa.")
        labels = {
            "Originali (17D)": tsne_labels["original"].to_numpy(),
            "t-SNE 5D": tsne_labels["tsne_5d"].to_numpy(),
            "t-SNE 2D": tsne_labels["tsne_2d"].to_numpy(),
            "PCA 5D": pca_labels["pca_5d"].to_numpy(),
            "PCA 2D": pca_labels["pca_2d"].to_numpy(),
        }

        reference = labels["Originali (17D)"]
        rows = []
        for name, coords in spaces.items():
            lab = labels[name]
            if len(lab) != len(coords):
                raise ValueError(f"{name}: {len(lab)} žymių, bet {len(coords)} objektų.")
            row = {
                "Erdve": name,
                "Algoritmas": "Hierarchinis (average, euclidean)",
                "k": len(np.unique(lab)),
                "Silhouette": round(silhouette_score(coords, lab, metric="euclidean"), 3),
                "CH": round(calinski_harabasz_score(coords, lab), 1),
                "DB": round(davies_bouldin_score(coords, lab), 3),
            }
            if name == "Originali (17D)":
                row.update({"ARI": "atskaita", "NMI": "atskaita", "Jaccard": "atskaita"})
            else:
                row.update({
                    "ARI": round(adjusted_rand_score(reference, lab), 3),
                    "NMI": round(normalized_mutual_info_score(reference, lab), 3),
                    "Jaccard": round(jaccard_pairs(reference, lab), 3),
                })
            rows.append(row)

        table = pd.DataFrame(rows)
        table.to_csv(REZ_DIR / "6_hierarchical_metrics.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(table.to_string(index=False))


    main()


# funkcijos/7_imciu_generavimas.py
def run_7_imciu_generavimas():
    from itertools import combinations

    import pandas as pd


    X, y = load_B()
    n_total = len(X)
    n_sample = round(SAMPLE_FRAC * n_total)

    rows = []
    index_sets = []
    for i in range(N_SAMPLES):
        idx = X.sample(n=n_sample, replace=False, random_state=i).index.sort_values()
        index_sets.append(set(idx))
        rows.append(pd.DataFrame({"imtis": i, "indeksas": idx}))

    samples = pd.concat(rows, ignore_index=True)
    samples.to_csv(NEW_SAMPLES_FILE, index=False)

    print(f"Objektu skaicius B aibeje: {n_total}")
    print(f"Imciu sk.: {N_SAMPLES}, objektu imtyje: {n_sample} ({SAMPLE_FRAC:.0%})")
    print(f"Failas issaugotas: {NEW_SAMPLES_FILE}")

    overlaps = [len(a & b) for a, b in combinations(index_sets, 2)]
    print(f"Imciu poros: {len(overlaps)}")
    print(f"Bendras objektu skaicius imtyse: vidurkis {sum(overlaps) / len(overlaps):.1f}, min {min(overlaps)}, max {max(overlaps)}")

    counts = pd.DataFrame({"visa_aibe": y.value_counts()})
    for i in range(N_SAMPLES):
        idx = samples.loc[samples["imtis"] == i, "indeksas"]
        counts[f"imtis_{i}"] = y.loc[idx].value_counts()
    counts = counts.fillna(0).astype(int)
    counts.index.name = "klase"
    counts.to_csv(REZ_DIR / "7_imciu_klases.csv")

    shares = counts.div(counts.sum(axis=0), axis=1) * 100
    deviation = shares.drop(columns="visa_aibe").sub(shares["visa_aibe"], axis=0).abs()
    summary = pd.DataFrame({
        "visa_aibe_proc": shares["visa_aibe"].round(2),
        "imciu_min": counts.drop(columns="visa_aibe").min(axis=1),
        "imciu_max": counts.drop(columns="visa_aibe").max(axis=1),
        "max_nuokrypis_proc_p": deviation.max(axis=1).round(2),
    })
    print()
    print("Klasiu pasiskirstymas imtyse:")
    print(counts.to_string())
    print()
    print(f"Failas isaugotas: {REZ_DIR / '7_imciu_klases.csv'}")


# funkcijos/7_kmeans_stabilumas.py
def run_7_kmeans_stabilumas():
    from itertools import combinations

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        adjusted_rand_score,
        calinski_harabasz_score,
        davies_bouldin_score,
        normalized_mutual_info_score,
        silhouette_score,
    )
    from sklearn.metrics.cluster import pair_confusion_matrix


    K = 2
    INIT = "random_partition"
    SEED = RANDOM_STATE
    MAX_ITER = 300
    PARAMS = f"k = {K}, init = {INIT}, random_state = {SEED}"
    EXTERNAL = ["ARI", "NMI", "Jaccard"]
    INTERNAL = ["Silhouette", "CH", "DB"]
    COLOR = "#2a78d6"


    def assign(Xv, centers):
        distances = ((Xv[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)


    def update_centers(Xv, labels, centers):
        new_centers = centers.copy()
        for l in range(K):
            members = Xv[labels == l]
            if len(members) > 0:
                new_centers[l] = members.mean(axis=0)
        return new_centers


    def initial_centers(Xv, init, rng):
        while True:
            if init == "random_coords":
                centers = rng.uniform(Xv.min(axis=0), Xv.max(axis=0), size=(K, Xv.shape[1]))
                labels = assign(Xv, centers)
            else:
                labels = rng.integers(0, K, size=Xv.shape[0])
                centers = None
            if len(np.unique(labels)) == K:
                break
        if centers is None:
            centers = update_centers(Xv, labels, np.zeros((K, Xv.shape[1])))
        return centers


    def kmeans(Xv, init, seed):
        rng = np.random.default_rng(seed)
        centers = initial_centers(Xv, init, rng)
        labels = None
        for _ in range(MAX_ITER):
            new_labels = assign(Xv, centers)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            centers = update_centers(Xv, labels, centers)
        return labels


    def pair_jaccard(a, b):
        C = pair_confusion_matrix(a, b)
        return C[1, 1] / (C[1, 1] + C[0, 1] + C[1, 0])


    def compare_pair(la, lb):
        common = la.index.intersection(lb.index)
        a = la.loc[common].to_numpy()
        b = lb.loc[common].to_numpy()
        return {
            "bendri_objektai": len(common),
            "ARI": adjusted_rand_score(a, b),
            "NMI": normalized_mutual_info_score(a, b),
            "Jaccard": pair_jaccard(a, b),
        }


    def main():
        X_full, _ = load_B()
        reference = pd.Series(kmeans(X_full.to_numpy(), INIT, SEED), index=X_full.index)

        labels = []
        internal_rows = []
        label_rows = []
        for i in range(N_SAMPLES):
            X, _ = load_B_sample(i)
            Xv = X.to_numpy()
            l = kmeans(Xv, INIT, SEED)
            labels.append(pd.Series(l, index=X.index))
            sizes = np.sort(np.bincount(l, minlength=K))[::-1]
            vs_reference = compare_pair(reference, labels[-1])
            internal_rows.append({
                "imtis": i,
                "Silhouette": silhouette_score(Xv, l),
                "CH": calinski_harabasz_score(Xv, l),
                "DB": davies_bouldin_score(Xv, l),
                "klasteriu_dydziai": " / ".join(str(s) for s in sizes),
                **{f"{col}_su_atskaita": vs_reference[col] for col in EXTERNAL},
            })
            label_rows.append(pd.DataFrame({"imtis": i, "indeksas": X.index, "klasteris": l}))

        pd.concat(label_rows, ignore_index=True).to_csv(REZ_DIR / "7_kmeans_imciu_zymes.csv", index=False)

        internal = pd.DataFrame(internal_rows)
        internal.to_csv(REZ_DIR / "7_kmeans_vidiniai_matai_imtys.csv", index=False)

        pairs = pd.DataFrame([
            {"imtis_a": i, "imtis_b": j, **compare_pair(labels[i], labels[j])}
            for i, j in combinations(range(N_SAMPLES), 2)
        ])
        pairs.to_csv(REZ_DIR / "7_kmeans_poru_matai.csv", index=False)

        summary = {"algoritmas": "k-means", "parametrai": PARAMS, "poru_sk": len(pairs)}
        for col in EXTERNAL:
            summary[f"{col}_vid"] = round(pairs[col].mean(), 3)
            summary[f"{col}_sn"] = round(pairs[col].std(), 3)
            summary[f"{col}_min"] = round(pairs[col].min(), 3)
        for col in INTERNAL:
            summary[f"{col}_vid"] = round(internal[col].mean(), 3)
            summary[f"{col}_sn"] = round(internal[col].std(), 3)
        pd.DataFrame([summary]).to_csv(REZ_DIR / "7_kmeans_stabilumo_lentele.csv", index=False)

        print(f"k-means parametrai: {PARAMS}")
        print(f"Imciu sk.: {N_SAMPLES}, poru sk.: {len(pairs)}, bendru objektu poroje vidurkis: {pairs['bendri_objektai'].mean():.1f}")
        print()
        print("Stabilumas, vidurkis +/- SN [min]:")
        for col in EXTERNAL:
            print(f"  {col}: {summary[f'{col}_vid']:.3f} +/- {summary[f'{col}_sn']:.3f} [{summary[f'{col}_min']:.3f}]")
        print()
        print("Vidiniai matai per imtis, vidurkis +/- SN:")
        for col in INTERNAL:
            print(f"  {col}: {summary[f'{col}_vid']:.3f} +/- {summary[f'{col}_sn']:.3f}")
        print()
        ref_sizes = " / ".join(str(s) for s in np.sort(np.bincount(reference, minlength=K))[::-1])
        print(f"Atskaitos suskirstymas (visa B aibe, {len(reference)} obj.): {ref_sizes}")
        print("Imciu palyginimas su atskaitos suskirstymu ir klasteriu dydziai:")
        for _, r in internal.iterrows():
            print(f"  imtis {r['imtis']}: ARI {r['ARI_su_atskaita']:.3f}, NMI {r['NMI_su_atskaita']:.3f}, "
                  f"Jaccard {r['Jaccard_su_atskaita']:.3f}, dydziai {r['klasteriu_dydziai']}")

        fig, ax = plt.subplots(figsize=(7, 4.5))
        bp = ax.boxplot([pairs[col].to_numpy() for col in EXTERNAL], widths=0.5, patch_artist=True,
                        medianprops={"color": "#1f1f1e", "linewidth": 2},
                        whiskerprops={"color": "#6b6a64", "linewidth": 1},
                        capprops={"color": "#6b6a64", "linewidth": 1},
                        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "none",
                                    "markeredgecolor": "#6b6a64"},
                        boxprops={"linewidth": 0})
        for patch in bp["boxes"]:
            patch.set_facecolor(COLOR)
            patch.set_alpha(0.85)
        for x, col in enumerate(EXTERNAL, start=1):
            ax.scatter(np.full(len(pairs), x) + np.random.default_rng(x).uniform(-0.12, 0.12, len(pairs)),
                       pairs[col], s=10, color="#1f1f1e", alpha=0.45, zorder=3, linewidths=0)
        ax.set_xticks(range(1, len(EXTERNAL) + 1))
        ax.set_xticklabels(EXTERNAL)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Mato reikšmė")
        ax.grid(axis="y", color="#e4e3dd", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.set_title(f"k-means stabilumas originalioje erdvėje\n({N_SAMPLES} imčių po 80 %, {len(pairs)} poros)")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "7_kmeans_stabilumas_boxplot.png", dpi=200)
        print()
        print(f"Failas issaugotas i {IMG_DIR / '7_kmeans_stabilumas_boxplot.png'}")


    main()


# funkcijos/7_dbscan_stabilumas.py
def run_7_dbscan_stabilumas():
    from itertools import combinations

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.cluster import DBSCAN


    MIN_SAMPLES, EPS = REFERENCE_PARAMETERS
    PARAMS = f"min_samples = {MIN_SAMPLES}, eps = {EPS}"
    EXTERNAL = {
        "ARI": "adjusted_rand_index",
        "NMI": "normalized_mutual_info",
        "Jaccard": "jaccard",
    }
    INTERNAL = {
        "Silhouette": "silhouette",
        "CH": "calinski_harabasz",
        "DB": "davies_bouldin",
    }
    COLOR = "#2a78d6"


    def compare_pair(labels_a, labels_b):
        common = labels_a.index.intersection(labels_b.index)
        if common.empty:
            raise ValueError("Cannot compare clusterings with no shared rows.")
        metrics = partition_comparison_metrics(
            labels_a.loc[common].to_numpy(),
            labels_b.loc[common].to_numpy(),
        )
        return {
            "bendri_objektai": len(common),
            **{name: metrics[key] for name, key in EXTERNAL.items()},
        }


    def cluster_sizes(labels):
        cluster_labels = np.unique(labels[labels != -1])
        sizes = sorted(
            (int(np.count_nonzero(labels == label)) for label in cluster_labels),
            reverse=True,
        )
        return " / ".join(str(size) for size in sizes)


    def main():
        X_full, _ = load_B()
        X_full_values = validate_features(X_full.to_numpy())
        reference = pd.Series(
            original_reference_labels(X_full_values),
            index=X_full.index,
        )

        sample_labels = []
        internal_rows = []
        label_rows = []
        for sample_index in range(N_SAMPLES):
            X_sample, _ = load_B_sample(sample_index)
            X_values = validate_features(X_sample.to_numpy())
            labels = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(X_values)
            labels_series = pd.Series(labels, index=X_sample.index)
            sample_labels.append(labels_series)

            internal = clustering_metrics(X_values, labels)
            reference_comparison = compare_pair(reference, labels_series)
            internal_rows.append(
                {
                    "imtis": sample_index,
                    "n_clusters": internal["n_clusters"],
                    "noise_count": internal["noise_count"],
                    "noise_pct": internal["noise_pct"],
                    "Silhouette": internal["silhouette"],
                    "CH": internal["calinski_harabasz"],
                    "DB": internal["davies_bouldin"],
                    "klasteriu_dydziai": cluster_sizes(labels),
                    **{
                        f"{name}_su_atskaita": reference_comparison[name]
                        for name in EXTERNAL
                    },
                }
            )
            label_rows.append(
                pd.DataFrame(
                    {
                        "imtis": sample_index,
                        "indeksas": X_sample.index,
                        "klasteris": labels,
                    }
                )
            )

        pd.concat(label_rows, ignore_index=True).to_csv(
            REZ_DIR / "7_dbscan_imciu_zymes.csv", index=False
        )

        internal = pd.DataFrame(internal_rows)
        internal.to_csv(REZ_DIR / "7_dbscan_vidiniai_matai_imtys.csv", index=False)

        pair_rows = [
            {
                "imtis_a": sample_a,
                "imtis_b": sample_b,
                **compare_pair(sample_labels[sample_a], sample_labels[sample_b]),
            }
            for sample_a, sample_b in combinations(range(N_SAMPLES), 2)
        ]
        pairs = pd.DataFrame(pair_rows)
        pairs.to_csv(REZ_DIR / "7_dbscan_poru_matai.csv", index=False)

        summary = {
            "algoritmas": "DBSCAN",
            "parametrai": PARAMS,
            "poru_sk": len(pairs),
        }
        for name in EXTERNAL:
            summary[f"{name}_vid"] = round(pairs[name].mean(), 3)
            summary[f"{name}_sn"] = round(pairs[name].std(), 3)
            summary[f"{name}_min"] = round(pairs[name].min(), 3)
        for name in INTERNAL:
            summary[f"{name}_vid"] = round(internal[name].mean(), 3)
            summary[f"{name}_sn"] = round(internal[name].std(), 3)
        pd.DataFrame([summary]).to_csv(
            REZ_DIR / "7_dbscan_stabilumo_lentele.csv", index=False
        )

        print(f"DBSCAN parametrai: {PARAMS}")
        print(
            f"Imciu sk.: {N_SAMPLES}, poru sk.: {len(pairs)}, "
            f"bendru objektu poroje vidurkis: {pairs['bendri_objektai'].mean():.1f}"
        )
        print()
        print("Stabilumas tarp imciu poru, vidurkis +/- SN [min]:")
        for name in EXTERNAL:
            print(
                f"  {name}: {summary[f'{name}_vid']:.3f} "
                f"+/- {summary[f'{name}_sn']:.3f} "
                f"[{summary[f'{name}_min']:.3f}]"
            )
        print()
        print("Vidiniai matai per imtis (triuksmo taskai neitraukti), vidurkis +/- SN:")
        for name in INTERNAL:
            print(
                f"  {name}: {summary[f'{name}_vid']:.3f} "
                f"+/- {summary[f'{name}_sn']:.3f}"
            )
        print()
        reference_sizes = cluster_sizes(reference.to_numpy())
        reference_noise = int(np.count_nonzero(reference.to_numpy() == -1))
        print(
            f"Atskaitos suskirstymas ({len(reference)} objektu): "
            f"klasteriu dydziai {reference_sizes}; triuksmas {reference_noise}"
        )
        print("Imciu palyginimas su atskaitos suskirstymu:")
        for _, row in internal.iterrows():
            print(
                f"  imtis {int(row['imtis'])}: "
                f"klasteriu {int(row['n_clusters'])}, triuksmo {int(row['noise_count'])}, "
                f"ARI {row['ARI_su_atskaita']:.3f}, "
                f"NMI {row['NMI_su_atskaita']:.3f}, "
                f"Jaccard {row['Jaccard_su_atskaita']:.3f}, "
                f"dydziai {row['klasteriu_dydziai']}"
            )

        fig, ax = plt.subplots(figsize=(7, 4.5))
        boxplot = ax.boxplot(
            [pairs[name].to_numpy() for name in EXTERNAL],
            widths=0.5,
            patch_artist=True,
            medianprops={"color": "#1f1f1e", "linewidth": 2},
            whiskerprops={"color": "#6b6a64", "linewidth": 1},
            capprops={"color": "#6b6a64", "linewidth": 1},
            flierprops={
                "marker": "o",
                "markersize": 4,
                "markerfacecolor": "none",
                "markeredgecolor": "#6b6a64",
            },
            boxprops={"linewidth": 0},
        )
        for patch in boxplot["boxes"]:
            patch.set_facecolor(COLOR)
            patch.set_alpha(0.85)
        for x_position, name in enumerate(EXTERNAL, start=1):
            jitter = np.random.default_rng(x_position).uniform(
                -0.12, 0.12, len(pairs)
            )
            ax.scatter(
                np.full(len(pairs), x_position) + jitter,
                pairs[name],
                s=10,
                color="#1f1f1e",
                alpha=0.45,
                zorder=3,
                linewidths=0,
            )
        ax.set_xticks(range(1, len(EXTERNAL) + 1))
        ax.set_xticklabels(EXTERNAL)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Mato reikšmė")
        ax.grid(axis="y", color="#e4e3dd", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.set_title(
            f"DBSCAN stabilumas originalioje erdvėje\n"
            f"({N_SAMPLES} imciu po 80 %, {len(pairs)} poros)"
        )
        fig.tight_layout()
        output_path = IMG_DIR / "7_dbscan_stabilumas_boxplot.png"
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        print()
        print(f"Failas issaugotas i {output_path}")


    main()


# funkcijos/7_hierarchical_stabilumas.py
def run_7_hierarchical_stabilumas():
    from itertools import combinations

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from scipy.cluster.hierarchy import linkage, fcluster
    from sklearn.metrics import (
        adjusted_rand_score,
        normalized_mutual_info_score,
        silhouette_score,
        calinski_harabasz_score,
        davies_bouldin_score,
    )
    from sklearn.metrics.cluster import pair_confusion_matrix



    # Užfiksuoti geriausi parametrai
    LINKAGE = "average"
    METRIC = "euclidean"
    K = 2

    PARAMS = f"linkage={LINKAGE}, metric={METRIC}, k={K}"
    EXTERNAL = ["ARI", "NMI", "Jaccard"]
    INTERNAL = ["Silhouette", "CH", "DB"]


    # Hierarchinis klasterizavimas
    def hierarchical_clustering(X):
        Z = linkage(X, method=LINKAGE, metric=METRIC)
        return fcluster(Z, t=K, criterion="maxclust")


    # Jaccard rodiklis
    def pair_jaccard(a, b):
        C = pair_confusion_matrix(a, b)
        denominator = C[1, 1] + C[0, 1] + C[1, 0]
        return C[1, 1] / denominator if denominator else np.nan


    # Dviejų klasterizavimo rezultatų palyginimas
    def compare_pair(la, lb):
        common = la.index.intersection(lb.index)
        a = la.loc[common].to_numpy()
        b = lb.loc[common].to_numpy()

        return {
            "bendri_objektai": len(common),
            "ARI": adjusted_rand_score(a, b),
            "NMI": normalized_mutual_info_score(a, b),
            "Jaccard": pair_jaccard(a, b),
        }


    def main():

        # 1. Atskaitos klasterizavimas su visa duomenų aibe
        X_full, _ = load_B()

        reference_labels = hierarchical_clustering(X_full.to_numpy())

        reference = pd.Series(
            reference_labels,
            index=X_full.index
        )

        labels = []
        internal_rows = []
        label_rows = []

        # 2. Klasterizavimas su 10 bendrų imčių
        for i in range(N_SAMPLES):

            X, _ = load_B_sample(i)
            Xv = X.to_numpy()

            l = hierarchical_clustering(Xv)

            labels.append(pd.Series(l, index=X.index))

            unique_labels = np.unique(l)
            sizes = np.sort(np.bincount(l)[1:])[::-1]

            # Vidiniai matai
            if len(unique_labels) >= 2 and len(unique_labels) < len(Xv):
                silhouette = silhouette_score(Xv, l)
                ch = calinski_harabasz_score(Xv, l)
                db = davies_bouldin_score(Xv, l)
            else:
                silhouette = np.nan
                ch = np.nan
                db = np.nan

            # Palyginimas su visos aibės rezultatu
            vs_reference = compare_pair(reference, labels[-1])

            internal_rows.append({
                "imtis": i,
                "Silhouette": silhouette,
                "CH": ch,
                "DB": db,
                "klasteriu_dydziai": " / ".join(str(s) for s in sizes),
                **{
                    f"{col}_su_atskaita": vs_reference[col]
                    for col in EXTERNAL
                },
            })

            label_rows.append(
                pd.DataFrame({
                    "imtis": i,
                    "indeksas": X.index,
                    "klasteris": l
                })
            )

        # 3. Išsaugomi klasterių priskyrimai
        pd.concat(
            label_rows,
            ignore_index=True
        ).to_csv(
            REZ_DIR / "7_hierarchical_imciu_zymes.csv",
            index=False
        )

        # 4. Vidiniai matai ir palyginimas su atskaita
        internal = pd.DataFrame(internal_rows)

        internal.to_csv(
            REZ_DIR / "7_hierarchical_vidiniai_matai_imtys.csv",
            index=False
        )

        # 5. Visų imčių porų palyginimas
        pairs = pd.DataFrame([
            {
                "imtis_a": i,
                "imtis_b": j,
                **compare_pair(labels[i], labels[j])
            }
            for i, j in combinations(range(N_SAMPLES), 2)
        ])

        pairs.to_csv(
            REZ_DIR / "7_hierarchical_poru_matai.csv",
            index=False
        )

        # 6. Suvestinė lentelė
        summary = {
            "algoritmas": "Hierarchical clustering",
            "parametrai": PARAMS,
            "poru_sk": len(pairs)
        }

        for col in EXTERNAL:
            summary[f"{col}_vid"] = round(pairs[col].mean(), 3)
            summary[f"{col}_sn"] = round(pairs[col].std(), 3)
            summary[f"{col}_min"] = round(pairs[col].min(), 3)

        for col in INTERNAL:
            summary[f"{col}_vid"] = round(internal[col].mean(), 3)
            summary[f"{col}_sn"] = round(internal[col].std(), 3)

        pd.DataFrame([summary]).to_csv(
            REZ_DIR / "7_hierarchical_stabilumo_lentele.csv",
            index=False
        )

        # 7. Rezultatų išvedimas
        print(f"Hierarchinio klasterizavimo parametrai: {PARAMS}")
        print(
            f"Imčių sk.: {N_SAMPLES}, porų sk.: {len(pairs)}, "
            f"bendrų objektų poroje vidurkis: "
            f"{pairs['bendri_objektai'].mean():.1f}"
        )

        print("\nStabilumas, vidurkis +/- SN [min]:")
        for col in EXTERNAL:
            print(
                f"  {col}: {summary[f'{col}_vid']:.3f} "
                f"+/- {summary[f'{col}_sn']:.3f} "
                f"[{summary[f'{col}_min']:.3f}]"
            )

        print("\nVidiniai matai per imtis, vidurkis +/- SN:")
        for col in INTERNAL:
            print(
                f"  {col}: {summary[f'{col}_vid']:.3f} "
                f"+/- {summary[f'{col}_sn']:.3f}"
            )

        ref_sizes = np.sort(np.bincount(reference_labels)[1:])[::-1]

        print(
            "\nAtskaitos suskirstymas "
            f"(visa B aibė, {len(reference)} objektų): "
            + " / ".join(str(s) for s in ref_sizes)
        )

        print("\nImčių palyginimas su atskaitos suskirstymu:")
        for _, r in internal.iterrows():
            print(
                f"  imtis {r['imtis']}: "
                f"ARI {r['ARI_su_atskaita']:.3f}, "
                f"NMI {r['NMI_su_atskaita']:.3f}, "
                f"Jaccard {r['Jaccard_su_atskaita']:.3f}, "
                f"dydziai {r['klasteriu_dydziai']}"
            )

        # 8. Stabilumo diagrama
        fig, ax = plt.subplots(figsize=(7, 4.5))

        ax.boxplot(
            [pairs[col].to_numpy() for col in EXTERNAL],
            tick_labels=EXTERNAL
        )

        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Mato reikšmė")
        ax.set_title(
            f"Hierarchinio klasterizavimo stabilumas\n"
            f"({N_SAMPLES} imčių po 80 %, {len(pairs)} poros)"
        )

        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

        fig.savefig(
            IMG_DIR / "7_hierarchical_stabilumas_boxplot.png",
            dpi=200
        )

        plt.close(fig)

        print("\nVisi rezultatai išsaugoti!")
        print("Grafikas: img/7_hierarchical_stabilumas_boxplot.png")


    main()

# Visi skriptai priklausomybiu tvarka
SCRIPTS = {
    "2_pca_dispersija": run_2_pca_dispersija,
    "3_aprasamoji": run_3_aprasamoji,
    "3_cluster_visuals": run_3_cluster_visuals,
    "3_elbow": run_3_elbow,
    "3_silhoutte": run_3_silhoutte,
    "4_kmeans_full": run_4_kmeans_full,
    "4_kmeans_random_coords": run_4_kmeans_random_coords,
    "4_projekcijos": run_4_projekcijos,
    "DBSCAN": run_DBSCAN,
    "4_hierarchical_parametru_tyrimas": run_4_hierarchical_parametru_tyrimas,
    "4_hierarchical_interpretacija": run_4_hierarchical_interpretacija,
    "5_kmeans_pca": run_5_kmeans_pca,
    "5_kmeans_tsne": run_5_kmeans_tsne,
    "5_kmeans_shared": run_5_kmeans_shared,
    "5_dbscan_pca": run_5_dbscan_pca,
    "5_dbscan_tsne": run_5_dbscan_tsne,
    "5_dbscan_shared": run_5_dbscan_shared,
    "5_hierarchical_pca": run_5_hierarchical_pca,
    "5_hierarchical_tsne": run_5_hierarchical_tsne,
    "5_hierarchical_shared": run_5_hierarchical_shared,
    "6_kmeans_matai": run_6_kmeans_matai,
    "6_hierarchical_matai": run_6_hierarchical_matai,
    "7_imciu_generavimas": run_7_imciu_generavimas,
    "7_kmeans_stabilumas": run_7_kmeans_stabilumas,
    "7_dbscan_stabilumas": run_7_dbscan_stabilumas,
    "7_hierarchical_stabilumas": run_7_hierarchical_stabilumas,
}


def section_of(name):
    # skyrius = failo pavadinimo prefiksas; DBSCAN.py priklauso 4 skyriui
    return "4" if name == "DBSCAN" else name.split("_", 1)[0]


SECTIONS = {}
for _name in SCRIPTS:
    SECTIONS.setdefault(section_of(_name), []).append(_name)


USAGE = """Naudojimas:
  python main.py all          # paleidzia visus skriptus
  python main.py <skyrius>    # paleidzia visus skyriaus skriptus, pvz. python main.py 4
  python main.py <skriptas>   # paleidzia viena skripta, pvz. python main.py 3_elbow
Galima nurodyti kelis argumentus, pvz. python main.py 3 5_kmeans_pca"""


def resolve(args):
    selected = []
    for arg in args:
        arg = arg.removesuffix(".py")
        if arg == "all":
            names = list(SCRIPTS)
        elif arg in SECTIONS:
            names = SECTIONS[arg]
        elif arg in SCRIPTS:
            names = [arg]
        else:
            raise SystemExit(f"Nezinomas argumentas: {arg}\n\n{USAGE}")
        selected += [n for n in names if n not in selected]
    return selected


def print_available():
    print(USAGE)
    print("\nSkyriai ir ju skriptai:")
    for section, names in SECTIONS.items():
        print(f"  {section}: {', '.join(names)}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print_available()
        sys.exit(1)
    for name in resolve(sys.argv[1:]):
        print(f"\n##### {name} #####")
        SCRIPTS[name]()
