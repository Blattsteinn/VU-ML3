"""Palygina hierarchinio klasterizavimo žymes sumažintose erdvėse su originalia."""
import numpy as np
import pandas as pd

from common import CSV_DIR, REZ_DIR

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


if __name__ == "__main__":
    main()

# SVARBU: skaitomi csv/ failai, kuriuos sugeneruoja
# 5_hierarchical_pca.py ir 5_hierarchical_tsne.py
