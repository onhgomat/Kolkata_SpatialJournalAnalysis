#!/usr/bin/env python3
"""Unified comparison of JMIS, Ward, SKATER, and spectral clustering."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import json
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(
        1,
        len(selected),
        figsize=(4.4 * len(selected), 4.8),
        constrained_layout=False,
    )
    if len(selected) == 1:
        axes = [axes]

    palette = [
        "#4477AA", "#EE6677", "#228833", "#CCBB44",
        "#66CCEE", "#AA3377",
    ]

    for ax, (name, values) in zip(axes, selected):
        k = int(values.nunique())
        grid = np.full((len(rows), len(cols)), np.nan)
        lookup = values.to_dict()
        for cell in cells.itertuples(index=False):
            label = lookup.get(str(cell.grid_id))
            if label is not None:
                grid[row_index[cell.row], col_index[cell.col]] = label

        cmap = ListedColormap(palette[:k])
        cmap.set_bad("#e6e6e6")
        ax.imshow(
            np.ma.masked_invalid(grid),
            cmap=cmap,
            interpolation="none",
            aspect="equal",
            origin="upper",
            vmin=-0.5,
            vmax=k - 0.5,
        )
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Grid column")
        ax.set_ylabel("Grid row")
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(rows)))
        ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)

        for cell in cells.itertuples(index=False):
            label = lookup.get(str(cell.grid_id))
            if label is not None:
                ax.text(
                    col_index[cell.col],
                    row_index[cell.row],
                    str(int(label)),
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="white",
                )

        handles = [
            Patch(
                facecolor=palette[i],
                edgecolor="black",
                label=f"Cluster {i}",
            )
            for i in range(k)
        ]
        handles.append(
            Patch(
                facecolor="#e6e6e6",
                edgecolor="black",
                label="Excluded",
            )
        )
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.13),
            ncol=min(k + 1, 4),
            frameon=False,
            fontsize=8,
        )

    fig.suptitle(
        "Spatial Clustering Comparison",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    for extension in ("png", "pdf"):
        fig.savefig(
            OUTPUT_DIR
            / f"clustering_comparison_heatmap.{extension}",
            dpi=600 if extension == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def make_metrics_figure(internal, comparison):
    skater_internal = internal[
        internal["method"].str.startswith("SKATER ")
    ].copy()
    ward_internal = internal[
        internal["method"].str.startswith("Ward ")
    ].copy()
    skater_comparison = comparison[
        comparison["method"].str.startswith("SKATER ")
    ].copy()

    for frame in (skater_internal, ward_internal, skater_comparison):
        frame["k"] = frame["method"].str.extract(r"k=(\d+)").astype(int)

    skater_internal = skater_internal.sort_values("k")
    ward_internal = ward_internal.sort_values("k")
    skater_comparison = skater_comparison.sort_values("k")

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)

    axes[0].plot(
        skater_internal["k"],
        skater_internal["silhouette"],
        marker="o",
        linewidth=1.8,
        label="SKATER",
    )
    axes[0].plot(
        ward_internal["k"],
        ward_internal["silhouette"],
        marker="s",
        linewidth=1.8,
        linestyle="--",
        label="Ward",
    )
    axes[0].set(
        xlabel="Number of clusters (k)",
        ylabel="Silhouette coefficient",
        title="(a) Internal separation",
        xticks=[2, 3, 4, 5, 6],
    )
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)

    axes[1].plot(
        skater_comparison["k"],
        skater_comparison["F1"],
        marker="o",
        linewidth=1.8,
        color="#4477AA",
    )
    axes[1].axhline(
        0.88,
        color="#666666",
        linestyle=":",
        linewidth=1,
    )
    axes[1].set(
        xlabel="Number of clusters (k)",
        ylabel="F1 score against JMIS Q75",
        title="(b) Boundary agreement",
        xticks=[2, 3, 4, 5, 6],
        ylim=(0, 1),
    )
    axes[1].grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    axes[1].annotate(
        "k=5",
        xy=(5, 0.88),
        xytext=(5.15, 0.82),
        arrowprops={"arrowstyle": "-", "color": "#666666"},
        fontsize=8,
    )

    fig.suptitle(
        "Clustering Sensitivity Across k",
        fontsize=12,
        fontweight="bold",
    )
    for extension in ("png", "pdf"):
        fig.savefig(
            OUTPUT_DIR / f"clustering_metrics_by_k.{extension}",
            dpi=600 if extension == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def save_publication_outputs(
    jmis_summary,
    internal,
    comparison,
    spectral,
):
    internal_publication = internal.copy()
    comparison_publication = comparison.copy()

    internal_columns = [
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
    ]
    comparison_columns = [
        "JMIS_Q75",
        "precision",
        "recall",
        "F1",
        "Jaccard",
        "MCC",
        "balanced_accuracy",
        "boundary_interior_JMIS_ratio",
    ]

    internal_publication[internal_columns] = (
        internal_publication[internal_columns].round(4)
    )
    comparison_publication[comparison_columns] = (
        comparison_publication[comparison_columns].round(4)
    )

    internal_publication.to_csv(
        OUTPUT_DIR / "table_internal_metrics_published.csv",
        index=False,
        float_format="%.4f",
    )
    comparison_publication.to_csv(
        OUTPUT_DIR / "table_jmis_comparison_published.csv",
        index=False,
        float_format="%.4f",
    )
    jmis_summary.to_csv(
        OUTPUT_DIR / "table_jmis_primary_summary_published.csv",
        index=False,
        float_format="%.4f",
    )
    if not spectral.empty:
        spectral_publication = spectral.copy()
        spectral_columns = [
            column for column in spectral_publication.columns
            if "JMIS" in column or "affinity" in column
        ]
        spectral_publication[spectral_columns] = (
            spectral_publication[spectral_columns].round(4)
        )
        spectral_publication.to_csv(
            OUTPUT_DIR / "table_spectral_affinity_published.csv",
            index=False,
            float_format="%.4f",
        )

    latex_columns = [
        "method",
        "number_of_clusters",
        "cluster_sizes",
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
    ]
    latex_internal = internal_publication[latex_columns].copy()
    latex_internal.to_latex(
        OUTPUT_DIR / "table_internal_metrics.tex",
        index=False,
        escape=True,
        column_format="lrrrrr",
        caption=(
            "Internal cluster validity metrics for Ward, spatially "
            "constrained Ward/SKATER-style clustering, and spectral clustering."
        ),
        label="tab:internal-clustering",
        float_format="%.4f",
    )

    latex_comparison = comparison_publication[
        [
            "method",
            "precision",
            "recall",
            "F1",
            "Jaccard",
            "MCC",
            "balanced_accuracy",
            "boundary_interior_JMIS_ratio",
        ]
    ].copy()
    latex_comparison.to_latex(
        OUTPUT_DIR / "table_jmis_comparison.tex",
        index=False,
        escape=True,
        column_format="lrrrrrrr",
        caption=(
            "Agreement between cluster boundaries and JMIS high-interface "
            "edges defined by the 75th percentile threshold."
        ),
        label="tab:jmis-clustering-comparison",
        float_format="%.4f",
    )

    recommendation = pd.DataFrame([
        {
            "method": "JMIS",
            "role": "Primary",
            "selection_basis": "Direct continuous edge-level morphological contrast",
        },
        {
            "method": "SKATER k=5",
            "role": "Supporting",
            "selection_basis": "Highest F1 among the tested SKATER configurations",
        },
        {
            "method": "Ward k=5",
            "role": "Comparison",
            "selection_basis": "Unconstrained feature-space benchmark",
        },
        {
            "method": "Spectral k=3",
            "role": "Sensitivity",
            "selection_basis": "Graph-based optional sensitivity check",
        },
    ])
    recommendation.to_csv(
        OUTPUT_DIR / "recommended_methodology.csv",
        index=False,
    )

    metadata = {
        "shared_input": {
            "valid_cells": 34,
            "rook_edges": 54,
            "standardized_features": ["RFD_z", "BFD_z"],
        },
        "primary_method": "JMIS",
        "supporting_method": "SKATER k=5",
        "comparison_method": "Ward k=5",
        "sensitivity_method": "Spectral k=3",
        "JMIS_reference": "Edges with JMIS >= empirical 75th percentile",
        "method_note": (
            "SKATER-style assignments use Ward linkage with a rook "
            "adjacency connectivity constraint; they are not presented as "
            "a direct reimplementation of an external SKATER package."
        ),
        "cluster_label_note": (
            "Cluster IDs are canonicalized by ascending RFD_z centroid "
            "and then BFD_z centroid."
        ),
        "figure_resolution_dpi": 600,
    }
    (OUTPUT_DIR / "methodology_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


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
    save_publication_outputs(
        jmis_summary,
        internal,
        comparison,
        spectral,
    )
    make_heatmap_figure(cells, assignments)
    make_metrics_figure(internal, comparison)

    print("JMIS Q75:", f"{q75:.12f}")
    print("\nInternal metrics:")
    print(internal.round(6).to_string(index=False))
    print("\nJMIS-reference comparison:")
    print(comparison.round(6).to_string(index=False))
    print(f"\nSaved: {OUTPUT_DIR}")


if __name__ == "__main__":
    evaluate()
