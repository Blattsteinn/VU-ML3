"""Hierarchinis klasterizavimas originalioje ir t-SNE sumažintose erdvėse."""
import numpy as np
import pandas as pd

from common import REZ_DIR, load_B
from hierarchical_common import (
    K, LINKAGE, METRIC, cluster, align_to_reference, save_dendrogram,
    save_profiles, plot_clusters, tsne_2d, tsne_5d,
)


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


if __name__ == "__main__":
    main()
