#!/usr/bin/env python3
"""Generate reproducible Ward and spatially constrained clustering assignments."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering


ROOT = Path(__file__).resolve().parent
CELLS_FILE = ROOT / "valid_standardized_cells.csv"
EDGES_FILE = ROOT / "rook_adjacency_edges.csv"
WARD_DIR = ROOT / "ward_results"
SKATER_DIR = ROOT / "skater_results"
K_VALUES = [2, 3, 4, 5, 6]


def load_inputs():
    cells = pd.read_csv(CELLS_FILE)
    edges = pd.read_csv(EDGES_FILE)

    required_cells = {"grid_id", "row", "col", "RFD_z", "BFD_z"}
    required_edges = {"cell_1", "cell_2"}
    missing_cells = required_cells - set(cells.columns)
    missing_edges = required_edges - set(edges.columns)
    if missing_cells:
        raise ValueError(
            f"Missing standardized cell columns: {sorted(missing_cells)}"
        )
    if missing_edges:
        raise ValueError(f"Missing rook edge columns: {sorted(missing_edges)}")
    if cells["grid_id"].duplicated().any():
        raise ValueError("Duplicate grid_id values.")

    cells = cells.copy()
    cells["grid_id"] = cells["grid_id"].astype(str)
    edges = edges.copy()
    edges["cell_1"] = edges["cell_1"].astype(str)
    edges["cell_2"] = edges["cell_2"].astype(str)
    return cells, edges


def build_connectivity(cells, edges):
    cell_ids = cells["grid_id"].tolist()
    index = {cell_id: i for i, cell_id in enumerate(cell_ids)}
    connectivity = np.zeros((len(cell_ids), len(cell_ids)), dtype=int)

    unknown = (
        set(edges["cell_1"]).union(set(edges["cell_2"])) - set(cell_ids)
    )
    if unknown:
        raise ValueError(
            f"Rook edges reference unknown cells: {sorted(unknown)[:10]}"
        )

    for edge in edges.itertuples(index=False):
        i = index[edge.cell_1]
        j = index[edge.cell_2]
        connectivity[i, j] = 1
        connectivity[j, i] = 1
    return connectivity


def cluster(features, k, connectivity=None):
    model = AgglomerativeClustering(
        n_clusters=k,
        metric="euclidean",
        linkage="ward",
        connectivity=connectivity,
    )
    return model.fit_predict(features)


def canonicalize_labels(features, labels):
    """Assign labels in a stable order based on standardized feature centroids."""
    centroids = np.column_stack([
        np.array([
            features[labels == cluster, 0].mean()
            for cluster in range(labels.max() + 1)
        ]),
        np.array([
            features[labels == cluster, 1].mean()
            for cluster in range(labels.max() + 1)
        ]),
    ])
    order = np.lexsort((centroids[:, 1], centroids[:, 0]))
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[label] for label in labels], dtype=int)


def save_assignments(cells, labels, k, output_dir, method):
    output = cells[
        ["grid_id", "row", "col", "RFD_z", "BFD_z"]
    ].copy()
    output[f"{method}_cluster"] = labels.astype(int)
    output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_dir / f"{method}_assignments_k{k}.csv", index=False)


def main():
    cells, edges = load_inputs()
    features = cells[["RFD_z", "BFD_z"]].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("RFD_z/BFD_z contain missing or infinite values.")
    connectivity = build_connectivity(cells, edges)

    print("Running Ward and SKATER-style spatial clustering...")
    print(f"Valid cells: {len(cells)} | Rook edges: {len(edges)}")

    for k in K_VALUES:
        ward_labels = cluster(features, k)
        skater_labels = cluster(features, k, connectivity)
        ward_labels = canonicalize_labels(features, ward_labels)
        skater_labels = canonicalize_labels(features, skater_labels)
        save_assignments(cells, ward_labels, k, WARD_DIR, "ward")
        save_assignments(cells, skater_labels, k, SKATER_DIR, "skater")
        print(
            f"k={k}: Ward sizes={np.bincount(ward_labels).tolist()}, "
            f"SKATER sizes={np.bincount(skater_labels).tolist()}"
        )


if __name__ == "__main__":
    main()
