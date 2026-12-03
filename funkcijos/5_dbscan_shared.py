import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN as DBSCANModel

from DBSCAN import (
    REFERENCE_PARAMETERS,
    estimate_knee_eps,
    original_reference_labels,
    partition_comparison_metrics,
    validate_features,
)
from common import CSV_DIR, REZ_DIR, load_B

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


if __name__ == "__main__":
    main()
