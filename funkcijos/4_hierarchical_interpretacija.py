"""Hierarchinio klasterizavimo (average, euclidean) klasteriu interpretacija skirtingiems k."""
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster

from common import REZ_DIR, load_B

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


if __name__ == "__main__":
    main()
