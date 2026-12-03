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

from common import CSV_DIR, REZ_DIR, IMG_DIR, RANDOM_STATE, load_B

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


def main():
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


if __name__ == "__main__":
    main()