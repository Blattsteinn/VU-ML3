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

from common import REZ_DIR, IMG_DIR, N_SAMPLES, load_B, load_B_sample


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


if __name__ == "__main__":
    main()
