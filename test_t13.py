#!/usr/bin/env python3
"""Cross-check unified clustering evaluation outputs on real data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
EVALUATION_DIR = ROOT / "clustering_evaluation"


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}: {name}" + (
        f" | {detail}" if detail else ""
    ))
    return bool(condition)


def main():
    checks = []

    required = [
        "jmis_summary.csv",
        "clustering_internal_metrics.csv",
        "clustering_comparison_metrics.csv",
        "clustering_comparison_heatmap.png",
        "clustering_comparison_heatmap.pdf",
        "clustering_metrics_by_k.png",
        "clustering_metrics_by_k.pdf",
        "spectral_jmis_affinity_metrics.csv",
        "table_internal_metrics_published.csv",
        "table_jmis_comparison_published.csv",
        "table_internal_metrics.tex",
        "table_jmis_comparison.tex",
        "methodology_metadata.json",
        "recommended_methodology.csv",
    ]
    for name in required:
        checks.append(check(
            f"Required output exists: {name}",
            (EVALUATION_DIR / name).exists(),
        ))

    if not all(checks):
        sys.exit(1)

    jmis = pd.read_csv(EVALUATION_DIR / "jmis_summary.csv").iloc[0]
    comparison = pd.read_csv(
        EVALUATION_DIR / "clustering_comparison_metrics.csv"
    ).set_index("method")
    internal = pd.read_csv(
        EVALUATION_DIR / "clustering_internal_metrics.csv"
    ).set_index("method")
    spectral = pd.read_csv(
        EVALUATION_DIR / "spectral_jmis_affinity_metrics.csv"
    ).iloc[0]

    checks.append(check(
        "JMIS edge count",
        int(jmis["edge_count"]) == 54,
    ))
    checks.append(check(
        "JMIS Q75 golden value",
        np.isclose(jmis["JMIS_Q75"], 0.9426105778843015, atol=1e-9),
        f"{jmis['JMIS_Q75']:.12f}",
    ))
    checks.append(check(
        "JMIS high-interface count",
        int(jmis["high_interface_count"]) == 14,
    ))

    skater = comparison.loc["SKATER k=5"]
    checks.append(check(
        "SKATER k=5 precision",
        np.isclose(skater["precision"], 1.0, atol=1e-9),
    ))
    checks.append(check(
        "SKATER k=5 recall",
        np.isclose(skater["recall"], 11 / 14, atol=1e-9),
    ))
    checks.append(check(
        "SKATER k=5 F1",
        np.isclose(skater["F1"], 0.88, atol=1e-9),
    ))
    checks.append(check(
        "SKATER k=5 Jaccard",
        np.isclose(skater["Jaccard"], 11 / 14, atol=1e-9),
    ))
    checks.append(check(
        "SKATER k=5 silhouette",
        np.isclose(
            internal.loc["SKATER k=5", "silhouette"],
            0.210665459519065,
            atol=1e-9,
        ),
    ))

    spectral_checks = {
        "within_cluster_mean_JMIS": 0.6676983541807447,
        "between_cluster_mean_JMIS": 1.481437889151957,
        "within_cluster_mean_affinity": 0.6463354223832097,
        "between_cluster_mean_affinity": 0.15673881545030738,
    }
    for column, expected in spectral_checks.items():
        checks.append(check(
            f"Spectral {column}",
            np.isclose(spectral[column], expected, atol=1e-7),
            f"{spectral[column]:.8f}",
        ))

    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
