#!/usr/bin/env python3
"""Unified comparison of JMIS, Ward, SKATER, and spectral clustering."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    jaccard_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    silhouette_score,
)


ROOT = Path(__file__).resolve().parent
CELLS_FILE = ROOT / "valid_standardized_cells.csv"
JMIS_FILE = ROOT / "jmis_edge_results.csv"
WARD_DIR = ROOT / "ward_results"
SKATER_DIR = ROOT / "skater_results"
SPECTRAL_DIR = ROOT / "spectral_results"
OUTPUT_DIR = ROOT / "clustering_evaluation"
K_VALUES = [2, 3, 4, 5, 6]


def load_assignment(path, label_column, k):
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if "grid_id" not in frame or label_column not in frame:
        raise ValueError(f"Invalid assignment file: {path}")
    frame["grid_id"] = frame["grid_id"].astype(str)
    frame[label_column] = pd.to_numeric(
        frame[label_column], errors="raise"
    ).astype(int)
    if frame["grid_id"].duplicated().any():
        raise ValueError(f"Duplicate grid_id values in {path}")
    if set(frame[label_column]) != set(range(k)):
        raise ValueError(
            f"{path.name}: expected cluster IDs 0 through {k - 1}"
        )
    return frame.set_index("grid_id")[label_column]


def load_assignments(cells):
    assignments = {}
    for k in K_VALUES:
        ward = load_assignment(
            WARD_DIR / f"ward_assignments_k{k}.csv",
            "ward_cluster",
            k,
        )
        skater = load_assignment(
            SKATER_DIR / f"skater_assignments_k{k}.csv",
            "skater_cluster",
            k,
        )
        if ward is not None:
            assignments[f"Ward k={k}"] = ward.reindex(cells["grid_id"])
        if skater is not None:
            assignments[f"SKATER k={k}"] = skater.reindex(cells["grid_id"])

    spectral = load_assignment(
        SPECTRAL_DIR / "spectral_cluster_labels.csv",
        "spectral_cluster",
        3,
    )
    if spectral is not None:
        assignments["Spectral k=3"] = spectral.reindex(cells["grid_id"])
    if not assignments:
        raise FileNotFoundError(
            "No assignment files found. Run run_clustering_methods.py "
            "and Spatial_clustering.py first."
        )
    return assignments


def edge_predictions(edges, assignment):
    predictions = []
    labels = assignment.dropna()
    for edge in edges.itertuples(index=False):
        a = str(edge.cell_1)
        b = str(edge.cell_2)
        if a not in labels.index or b not in labels.index:
            raise ValueError("Edge references an unassigned cell.")
        predictions.append(int(labels.loc[a] != labels.loc[b]))
    return np.asarray(predictions, dtype=int)


def boundary_interior_ratio(jmis, predicted):
    boundary = jmis[predicted == 1]
    interior = jmis[predicted == 0]
    if len(boundary) == 0 or len(interior) == 0:
        return np.nan
    if np.isclose(interior.mean(), 0):
        return np.nan
    return float(boundary.mean() / interior.mean())


def spectral_jmis_summary(cells, edges, assignments):
    spectral = assignments.get("Spectral k=3")
    if spectral is None:
        return None

    labels = spectral.reindex(cells["grid_id"]).dropna()
    within_jmis = []
    between_jmis = []
    within_affinity = []
    between_affinity = []
    sigma = float(np.median(np.abs(edges["JMIS"].to_numpy(dtype=float))))

    for edge in edges.itertuples(index=False):
        a = str(edge.cell_1)
        b = str(edge.cell_2)
        if a not in labels.index or b not in labels.index:
            raise ValueError("Spectral edge references an unassigned cell.")
        same = int(labels.loc[a] == labels.loc[b])
        jmis_value = float(edge.JMIS)
        affinity = np.exp(
            -(jmis_value ** 2) / (2 * sigma ** 2)
        )
        if same:
            within_jmis.append(jmis_value)
            within_affinity.append(affinity)
        else:
            between_jmis.append(jmis_value)
            between_affinity.append(affinity)

    return {
        "method": "Spectral k=3",
        "number_of_clusters": 3,
        "cluster_sizes": str(dict(sorted(
            (int(value), int(count))
            for value, count in zip(*np.unique(
                labels.to_numpy(dtype=int),
                return_counts=True,
            ))
        ))),
        "within_cluster_mean_JMIS": float(np.mean(within_jmis)),
        "between_cluster_mean_JMIS": float(np.mean(between_jmis)),
        "within_cluster_mean_affinity": float(np.mean(within_affinity)),
        "between_cluster_mean_affinity": float(np.mean(between_affinity)),
    }


def make_heatmap_figure(cells, assignments):
    rows = sorted(cells["row"].unique())
    cols = sorted(cells["col"].unique())
    row_index = {value: i for i, value in enumerate(rows)}
    col_index = {value: i for i, value in enumerate(cols)}

    selected = [
        ("Ward k=5", assignments.get("Ward k=5")),
        ("SKATER k=5", assignments.get("SKATER k=5")),
        ("Spectral k=3", assignments.get("Spectral k=3")),
    ]
    selected = [(name, values) for name, values in selected if values is not None]
    if not selected:
        return

    fig, axes = plt.subplots(
        1,
        len(selected),
        figsize=(5 * len(selected), 5),
        constrained_layout=True,
    )
    if len(selected) == 1:
        axes = [axes]

    for ax, (name, values) in zip(axes, selected):
        k = int(values.nunique())
        grid = np.full((len(rows), len(cols)), np.nan)
        lookup = values.to_dict()
        for cell in cells.itertuples(index=False):
            label = lookup.get(str(cell.grid_id))
            if label is not None:
                grid[row_index[cell.row], col_index[cell.col]] = label
        cmap = plt.get_cmap("tab10").copy()
        cmap.set_bad("#e6e6e6")
        image = ax.imshow(
            np.ma.masked_invalid(grid),
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_title(name)
        ax.set_xlabel("Grid column")
        ax.set_ylabel("Grid row")
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(rows)))

    fig.suptitle("Spatial clustering comparison")
    fig.savefig(
        OUTPUT_DIR / "clustering_comparison_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def evaluate():
    cells = pd.read_csv(CELLS_FILE)
    cells["grid_id"] = cells["grid_id"].astype(str)
    required = {"grid_id", "row", "col", "RFD_z", "BFD_z"}
    missing = required - set(cells.columns)
    if missing:
        raise ValueError(f"Missing standardized cell columns: {sorted(missing)}")
    if cells["grid_id"].duplicated().any():
        raise ValueError("Duplicate grid_id values.")

    edges = pd.read_csv(JMIS_FILE)
    missing_edges = {"cell_1", "cell_2", "JMIS"} - set(edges.columns)
    if missing_edges:
        raise ValueError(f"Missing JMIS edge columns: {sorted(missing_edges)}")
    edges = edges.copy()
    edges["cell_1"] = edges["cell_1"].astype(str)
    edges["cell_2"] = edges["cell_2"].astype(str)
    jmis = edges["JMIS"].to_numpy(dtype=float)
    if not np.isfinite(jmis).all():
        raise ValueError("JMIS contains missing or infinite values.")

    q75 = float(np.quantile(jmis, 0.75))
    reference = (jmis >= q75).astype(int)
    assignments = load_assignments(cells)
    features = cells[["RFD_z", "BFD_z"]].to_numpy(dtype=float)

    internal_records = []
    comparison_records = []

    for name, assignment in assignments.items():
        if assignment.isna().any():
            raise ValueError(f"Incomplete assignments for {name}")
        labels = assignment.reindex(cells["grid_id"]).to_numpy(dtype=int)
        cluster_count = len(np.unique(labels))

        if cluster_count < 2:
            silhouette = np.nan
            calinski = np.nan
            davies = np.nan
        else:
            silhouette = silhouette_score(features, labels)
            calinski = calinski_harabasz_score(features, labels)
            davies = davies_bouldin_score(features, labels)

        internal_records.append({
            "method": name,
            "number_of_clusters": cluster_count,
            "cluster_sizes": str(dict(sorted(
                (int(value), int(count))
                for value, count in zip(*np.unique(labels, return_counts=True))
            ))),
            "silhouette": silhouette,
            "calinski_harabasz": calinski,
            "davies_bouldin": davies,
        })

        predicted = edge_predictions(edges, assignment)
        comparison_records.append({
            "method": name,
            "JMIS_Q75": q75,
            "reference_high_interface_edges": int(reference.sum()),
            "predicted_boundary_edges": int(predicted.sum()),
            "precision": precision_score(reference, predicted, zero_division=0),
            "recall": recall_score(reference, predicted, zero_division=0),
            "F1": f1_score(reference, predicted, zero_division=0),
            "Jaccard": jaccard_score(reference, predicted, zero_division=0),
            "MCC": matthews_corrcoef(reference, predicted),
            "balanced_accuracy": balanced_accuracy_score(
                reference,
                predicted,
            ),
            "boundary_interior_JMIS_ratio": boundary_interior_ratio(
                jmis,
                predicted,
            ),
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    internal = pd.DataFrame(internal_records).sort_values("method")
    comparison = pd.DataFrame(comparison_records).sort_values("method")
    jmis_summary = pd.DataFrame([{
        "method": "JMIS",
        "edge_count": len(jmis),
        "mean_JMIS": float(np.mean(jmis)),
        "median_JMIS": float(np.median(jmis)),
        "sd_JMIS": float(np.std(jmis, ddof=1)),
        "JMIS_Q75": q75,
        "high_interface_count": int(reference.sum()),
    }])
    spectral_summary = spectral_jmis_summary(cells, edges, assignments)
    spectral = (
        pd.DataFrame([spectral_summary])
        if spectral_summary is not None
        else pd.DataFrame()
    )
    internal.to_csv(
        OUTPUT_DIR / "clustering_internal_metrics.csv",
        index=False,
    )
    comparison.to_csv(
        OUTPUT_DIR / "clustering_comparison_metrics.csv",
        index=False,
    )
    jmis_summary.to_csv(
        OUTPUT_DIR / "jmis_summary.csv",
        index=False,
    )
    if not spectral.empty:
        spectral.to_csv(
            OUTPUT_DIR / "spectral_jmis_affinity_metrics.csv",
            index=False,
        )
    make_heatmap_figure(cells, assignments)

    print("JMIS Q75:", f"{q75:.12f}")
    print("\nInternal metrics:")
    print(internal.round(6).to_string(index=False))
    print("\nJMIS-reference comparison:")
    print(comparison.round(6).to_string(index=False))
    print(f"\nSaved: {OUTPUT_DIR}")


if __name__ == "__main__":
    evaluate()
