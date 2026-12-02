import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from common import CSV_DIR

SOURCES = {
    "original": ("DBSCAN_experiments.csv", "DBSCAN_all_labels.csv"),
    "tsne_2d": ("5_dbscan_tsne_2d_experiments.csv", "5_dbscan_tsne_2d_labels.csv"),
    "tsne_5d": ("5_dbscan_tsne_5d_experiments.csv", "5_dbscan_tsne_5d_labels.csv"),
    "pca_2d": ("5_dbscan_pca_2d_experiments.csv", "5_dbscan_pca_2d_labels.csv"),
    "pca_5d": ("5_dbscan_pca_5d_experiments.csv", "5_dbscan_pca_5d_labels.csv"),
}
NAMES = {
    "tsne_2d": "t-SNE 2D",
    "tsne_5d": "t-SNE 5D",
    "pca_2d": "PCA 2D",
    "pca_5d": "PCA 5D",
}

# Set the reduced-space pairs after reviewing their experiment CSV files.
SELECTED_PARAMETERS: dict[str, tuple[int, float] | None] = {
    "original": (8, 2.176),
    "tsne_2d": (3, 1.127),
    "tsne_5d": (3, 0.768),
    "pca_2d": (6, 0.592),
    "pca_5d": (9, 1.007),
}


def overlap_table(original, reduced):
    table = pd.crosstab(
        pd.Series(original, name="original"),
        pd.Series(reduced, name="reduced"),
    )
    table.index.name = "originali"
    table.columns.name = "sumazinta"
    return table


def selected_parameters(space):
    selected = SELECTED_PARAMETERS[space]
    if selected is None:
        raise ValueError(
            f"Set SELECTED_PARAMETERS[{space!r}] after reviewing its experiments CSV."
        )
    return selected


def load_selected_labels(space):
    min_samples, eps = selected_parameters(space)
    experiments_file, labels_file = SOURCES[space]
    experiments = pd.read_csv(CSV_DIR / experiments_file)
    labels = pd.read_csv(CSV_DIR / labels_file)

    required_columns = {"run_id", "min_samples", "eps"}
    if not required_columns.issubset(experiments.columns):
        raise ValueError(f"{experiments_file} is missing required run metadata.")
    matches = experiments.loc[
        (experiments["min_samples"] == min_samples)
        & np.isclose(experiments["eps"], eps, rtol=0, atol=5e-4)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely find min_samples={min_samples}, eps={eps:g} "
            f"in {experiments_file}."
        )

    run_id = matches.iloc[0]["run_id"]
    if run_id not in labels.columns:
        raise ValueError(f"Labels for run {run_id!r} are missing from {labels_file}.")
    return labels[run_id].to_numpy(), float(matches.iloc[0]["eps"])


def main():
    unselected = [
        space for space, pair in SELECTED_PARAMETERS.items() if pair is None
    ]
    if unselected:
        raise ValueError(
            "Choose one (min_samples, eps) pair for each reduced space in "
            f"SELECTED_PARAMETERS: {', '.join(unselected)}."
        )

    original, original_eps = load_selected_labels("original")
    original_min_samples, _ = selected_parameters("original")
    rows = []
    for space in ("tsne_2d", "tsne_5d", "pca_2d", "pca_5d"):
        reduced, reduced_eps = load_selected_labels(space)
        if len(reduced) != len(original):
            raise ValueError(f"{space} labels do not match the original row count.")

        table = overlap_table(original, reduced)
        ari = adjusted_rand_score(original, reduced)
        original_clusters = len(set(original) - {-1})
        reduced_clusters = len(set(reduced) - {-1})
        original_noise = int(np.sum(original == -1))
        reduced_noise = int(np.sum(reduced == -1))
        selected_min_samples, _ = selected_parameters(space)
        rows.append(
            {
                "space": NAMES[space],
                "original_min_samples": original_min_samples,
                "original_eps": original_eps,
                "reduced_min_samples": selected_min_samples,
                "reduced_eps": reduced_eps,
                "adjusted_rand_index": ari,
                "original_clusters": original_clusters,
                "reduced_clusters": reduced_clusters,
                "original_noise": original_noise,
                "reduced_noise": reduced_noise,
            }
        )
        print(
            f"{NAMES[space]} (min_samples={selected_min_samples}, "
            f"eps={reduced_eps:g}): adjusted Rand index = {ari:.4f}"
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
    summary.to_csv(CSV_DIR / "5_dbscan_agreement.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
