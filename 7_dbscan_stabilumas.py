from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

from DBSCAN import (
    REFERENCE_PARAMETERS,
    clustering_metrics,
    original_reference_labels,
    partition_comparison_metrics,
    validate_features,
)
from common import CSV_DIR, IMG_DIR, N_SAMPLES, load_B, load_B_sample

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
        CSV_DIR / "7_dbscan_imciu_zymes.csv", index=False
    )

    internal = pd.DataFrame(internal_rows)
    internal.to_csv(CSV_DIR / "7_dbscan_vidiniai_matai_imtys.csv", index=False)

    pair_rows = [
        {
            "imtis_a": sample_a,
            "imtis_b": sample_b,
            **compare_pair(sample_labels[sample_a], sample_labels[sample_b]),
        }
        for sample_a, sample_b in combinations(range(N_SAMPLES), 2)
    ]
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(CSV_DIR / "7_dbscan_poru_matai.csv", index=False)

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
        CSV_DIR / "7_dbscan_stabilumo_lentele.csv", index=False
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


if __name__ == "__main__":
    main()
