# ============================================================
# SPECTRAL CLUSTERING
# Kolkata Spatial Journal Analysis
#
# Method:
# 1. Rook adjacency graph
# 2. Gaussian JMIS affinity
# 3. Spectral clustering with cluster_qr
# 4. K-means assignment for stability analysis
# 5. Sigma sensitivity analysis (0.5x, 1x, 2x)
# 6. CSV outputs and heatmaps
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "spectral_results"

OUTPUT_DIR.mkdir(exist_ok=True)

N_CLUSTERS = 3
N_STABILITY_RUNS = 20
RANDOM_STATE = 42

SIGMA_MULTIPLIERS = [0.5, 1.0, 2.0]


# ============================================================
# LOAD DATASETS
# ============================================================

print("\nLoading datasets...")

edges = pd.read_csv(BASE_DIR / "rook_adjacency_edges.csv")
jmis = pd.read_csv(BASE_DIR / "jmis_edge_results.csv")
cells = pd.read_csv(BASE_DIR / "valid_standardized_cells.csv")

print("Datasets loaded successfully.")

required_edge_columns = {"cell_1", "cell_2"}
required_jmis_columns = {"cell_1", "cell_2", "JMIS"}
required_cell_columns = {"grid_id", "row", "col"}

if not required_edge_columns.issubset(edges.columns):
    raise ValueError("Missing required columns in rook_adjacency_edges.csv")

if not required_jmis_columns.issubset(jmis.columns):
    raise ValueError("Missing required columns in jmis_edge_results.csv")

if not required_cell_columns.issubset(cells.columns):
    raise ValueError("Missing required columns in valid_standardized_cells.csv")


# ============================================================
# PREPARE EDGE IDENTIFIERS
# ============================================================

def create_edge_key(cell_a, cell_b):
    """Create an order-independent key for an edge."""
    a = str(cell_a)
    b = str(cell_b)
    return tuple(sorted((a, b)))


edges = edges.copy()
jmis = jmis.copy()
cells = cells.copy()

edges["cell_1"] = edges["cell_1"].astype(str)
edges["cell_2"] = edges["cell_2"].astype(str)

jmis["cell_1"] = jmis["cell_1"].astype(str)
jmis["cell_2"] = jmis["cell_2"].astype(str)

cells["grid_id"] = cells["grid_id"].astype(str)

edges["edge_key"] = edges.apply(
    lambda x: create_edge_key(x["cell_1"], x["cell_2"]),
    axis=1
)

jmis["edge_key"] = jmis.apply(
    lambda x: create_edge_key(x["cell_1"], x["cell_2"]),
    axis=1
)

if jmis["edge_key"].duplicated().any():
    raise ValueError("Duplicate edges found in jmis_edge_results.csv")

if cells["grid_id"].duplicated().any():
    raise ValueError("Duplicate grid_id values found in valid_standardized_cells.csv")


# ============================================================
# MERGE ROOK EDGES WITH JMIS VALUES
# ============================================================

edges = edges.merge(
    jmis[["edge_key", "JMIS"]],
    on="edge_key",
    how="left"
)

edges["JMIS"] = pd.to_numeric(edges["JMIS"], errors="coerce")

if edges["JMIS"].isna().any():
    missing_count = edges["JMIS"].isna().sum()
    raise ValueError(
        f"{missing_count} rook edges have missing JMIS values. "
        "Check the edge identifiers in both CSV files."
    )

if not np.isfinite(edges["JMIS"]).all():
    raise ValueError("JMIS contains infinite or invalid values.")

print("\nMerged edge data:")
print(edges[["cell_1", "cell_2", "JMIS"]].head())

print("\nNumber of rook edges:", len(edges))
print("Number of valid cells:", len(cells))


# ============================================================
# CREATE CELL INDEX
# ============================================================

cell_ids = cells["grid_id"].tolist()
n_cells = len(cell_ids)

cell_index = {
    cell_id: index
    for index, cell_id in enumerate(cell_ids)
}

unknown_cells = set(edges["cell_1"]).union(
    set(edges["cell_2"])
) - set(cell_ids)

if unknown_cells:
    raise ValueError(
        f"Edge data contains cells absent from the cell dataset: "
        f"{list(unknown_cells)[:10]}"
    )


# ============================================================
# CALCULATE BASELINE SIGMA
# ============================================================

baseline_sigma = float(np.median(np.abs(edges["JMIS"].values)))

if not np.isfinite(baseline_sigma) or baseline_sigma <= 0:
    raise ValueError(
        "Baseline sigma is zero or invalid. "
        "Check the JMIS values before proceeding."
    )

print("\nBaseline sigma:", baseline_sigma)


# ============================================================
# BUILD GAUSSIAN AFFINITY MATRIX
# ============================================================

def build_affinity_matrix(edge_data, sigma, cell_count):
    """
    Gaussian affinity:
    W(i,j) = exp(-JMIS(i,j)^2 / (2 * sigma^2))

    Only rook-adjacent cells receive an affinity.
    """

    affinity = np.zeros((cell_count, cell_count), dtype=float)

    for _, edge in edge_data.iterrows():

        i = cell_index[edge["cell_1"]]
        j = cell_index[edge["cell_2"]]

        jmis_value = float(edge["JMIS"])

        weight = np.exp(
            -(jmis_value ** 2) / (2 * sigma ** 2)
        )

        affinity[i, j] = weight
        affinity[j, i] = weight

    return affinity


# ============================================================
# RUN SPECTRAL CLUSTERING
# ============================================================

def run_spectral_clustering(affinity, assignment_method, random_state=42):

    model = SpectralClustering(
        n_clusters=N_CLUSTERS,
        affinity="precomputed",
        assign_labels=assignment_method,
        eigen_solver="arpack",
        random_state=random_state,
        n_init=10
    )

    return model.fit_predict(affinity)


# ============================================================
# GENERATE HEATMAPS
# ============================================================

def save_affinity_heatmap(affinity, filename, title):

    plt.figure(figsize=(10, 8))

    plt.imshow(
        affinity,
        cmap="viridis",
        interpolation="nearest",
        aspect="auto"
    )

    plt.colorbar(label="Gaussian Affinity")
    plt.title(title)
    plt.xlabel("Cell Index")
    plt.ylabel("Cell Index")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()


def save_spatial_heatmap(labels, filename, title):

    spatial_data = cells.copy()
    spatial_data["cluster"] = labels

    row_values = sorted(spatial_data["row"].unique())
    col_values = sorted(spatial_data["col"].unique())

    row_index = {
        value: index for index, value in enumerate(row_values)
    }

    col_index = {
        value: index for index, value in enumerate(col_values)
    }

    spatial_grid = np.full(
        (len(row_values), len(col_values)),
        -1,
        dtype=int
    )

    for _, record in spatial_data.iterrows():

        r = row_index[record["row"]]
        c = col_index[record["col"]]

        spatial_grid[r, c] = int(record["cluster"])

    plt.figure(figsize=(10, 8))

    masked_grid = np.ma.masked_where(
        spatial_grid == -1,
        spatial_grid
    )

    plt.imshow(
        masked_grid,
        cmap="tab10",
        interpolation="nearest",
        aspect="auto"
    )

    plt.colorbar(label="Cluster")
    plt.title(title)
    plt.xlabel("Grid Column")
    plt.ylabel("Grid Row")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()


# ============================================================
# SIGMA SENSITIVITY ANALYSIS
# ============================================================

print("\nRunning sigma sensitivity analysis...")

sigma_labels = {}
sensitivity_records = []

for multiplier in SIGMA_MULTIPLIERS:

    sigma = baseline_sigma * multiplier

    print(f"\nRunning clustering for {multiplier}x sigma...")
    print("Sigma value:", sigma)

    affinity = build_affinity_matrix(
        edges,
        sigma,
        n_cells
    )

    # Primary method: cluster_qr
    labels = run_spectral_clustering(
        affinity,
        assignment_method="cluster_qr",
        random_state=RANDOM_STATE
    )

    sigma_labels[multiplier] = labels

    # Save spatial cluster heatmap
    save_spatial_heatmap(
        labels,
        f"sigma_{multiplier}x_heatmap.png",
        f"Spectral Clustering - Sigma {multiplier}x"
    )

    # Save affinity heatmap for baseline sigma
    if multiplier == 1.0:

        save_affinity_heatmap(
            affinity,
            "affinity_heatmap.png",
            "Gaussian Affinity Matrix"
        )

    unique, counts = np.unique(labels, return_counts=True)

    cluster_distribution = {
        int(cluster): int(count)
        for cluster, count in zip(unique, counts)
    }

    sensitivity_records.append({
        "sigma_multiplier": multiplier,
        "sigma_value": sigma,
        "number_of_clusters": len(unique),
        "cluster_distribution": str(cluster_distribution)
    })


# ============================================================
# SAVE PRIMARY SPECTRAL CLUSTER LABELS
# ============================================================

primary_labels = sigma_labels[1.0]

label_results = cells[["grid_id", "row", "col"]].copy()

label_results["spectral_cluster"] = primary_labels

label_results.to_csv(
    OUTPUT_DIR / "spectral_cluster_labels.csv",
    index=False
)

print("\nPrimary cluster labels saved.")


# ============================================================
# SAVE SIGMA SENSITIVITY RESULTS
# ============================================================

sensitivity_df = pd.DataFrame(sensitivity_records)

sensitivity_df.to_csv(
    OUTPUT_DIR / "sigma_sensitivity_results.csv",
    index=False
)


# ============================================================
# COMPARE CLUSTER ASSIGNMENTS ACROSS SIGMA VALUES
# ============================================================

multipliers = SIGMA_MULTIPLIERS

agreement_matrix = np.zeros(
    (len(multipliers), len(multipliers))
)

for i, sigma_a in enumerate(multipliers):

    for j, sigma_b in enumerate(multipliers):

        agreement_matrix[i, j] = adjusted_rand_score(
            sigma_labels[sigma_a],
            sigma_labels[sigma_b]
        )

agreement_df = pd.DataFrame(
    agreement_matrix,
    index=[f"{x}x" for x in multipliers],
    columns=[f"{x}x" for x in multipliers]
)

agreement_df.to_csv(
    OUTPUT_DIR / "sigma_assignment_agreement.csv"
)

plt.figure(figsize=(8, 6))

plt.imshow(
    agreement_matrix,
    cmap="coolwarm",
    vmin=0,
    vmax=1
)

plt.colorbar(label="Adjusted Rand Index")

plt.xticks(
    range(len(multipliers)),
    [f"{x}x" for x in multipliers]
)

plt.yticks(
    range(len(multipliers)),
    [f"{x}x" for x in multipliers]
)

plt.title("Cluster Assignment Agreement Across Sigma Values")
plt.xlabel("Sigma")
plt.ylabel("Sigma")

for i in range(len(multipliers)):
    for j in range(len(multipliers)):
        plt.text(
            j,
            i,
            f"{agreement_matrix[i, j]:.3f}",
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sigma_assignment_agreement_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# K-MEANS ASSIGNMENT STABILITY ANALYSIS
# ============================================================

print("\nRunning K-means assignment stability analysis...")

baseline_affinity = build_affinity_matrix(
    edges,
    baseline_sigma,
    n_cells
)

kmeans_runs = []

for run in range(N_STABILITY_RUNS):

    labels = run_spectral_clustering(
        baseline_affinity,
        assignment_method="kmeans",
        random_state=RANDOM_STATE + run
    )

    kmeans_runs.append(labels)


# Pairwise ARI between all K-means runs
ari_scores = []

for i in range(len(kmeans_runs)):

    for j in range(i + 1, len(kmeans_runs)):

        score = adjusted_rand_score(
            kmeans_runs[i],
            kmeans_runs[j]
        )

        ari_scores.append(score)


stability_results = {
    "number_of_runs": N_STABILITY_RUNS,
    "mean_ARI": float(np.mean(ari_scores)),
    "std_ARI": float(np.std(ari_scores)),
    "minimum_ARI": float(np.min(ari_scores)),
    "maximum_ARI": float(np.max(ari_scores))
}

stability_df = pd.DataFrame([stability_results])

stability_df.to_csv(
    OUTPUT_DIR / "kmeans_stability_results.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========================================")
print("SPECTRAL CLUSTERING COMPLETED")
print("========================================")

print("\nPrimary method: cluster_qr")
print("Number of clusters:", N_CLUSTERS)
print("Baseline sigma:", baseline_sigma)

print("\nCluster distribution:")

unique, counts = np.unique(
    primary_labels,
    return_counts=True
)

for cluster, count in zip(unique, counts):
    print(f"Cluster {cluster}: {count} cells")

print("\nSigma agreement matrix:")
print(agreement_df)

print("\nK-means stability:")
print(stability_df)

print("\nAll results saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)

print("\n========================================")