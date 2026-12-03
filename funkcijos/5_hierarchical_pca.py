"""Hierarchinis klasterizavimas originalioje ir PCA sumažintose erdvėse."""
import numpy as np
import pandas as pd

from common import REZ_DIR, load_B
from hierarchical_common import (
    K, LINKAGE, METRIC, cluster, align_to_reference, save_dendrogram,
    save_profiles, plot_clusters, pca_spaces,
)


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


if __name__ == "__main__":
    main()
