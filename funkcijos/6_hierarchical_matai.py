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

from common import CSV_DIR, REZ_DIR, load_B
from hierarchical_common import pca_spaces, tsne_2d, tsne_5d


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


if __name__ == "__main__":
    main()
