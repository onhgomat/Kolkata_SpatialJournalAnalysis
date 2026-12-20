
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.patches import Rectangle


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = "Data_master_500m.csv"

OUTPUT_DIR = Path("heatmap_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

GRID_ROWS = 6
GRID_COLS = 7

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 400
})


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "grid_id",
    "row",
    "col",
    "RFD",
    "BFD",
    "low_data_road",
    "low_data_built"
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")


def to_bool(series):
    """Convert different Boolean representations safely."""
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


# Paired-valid cells:
# Both road and building support must be valid.
valid_mask = (
    ~to_bool(df["low_data_road"])
    & ~to_bool(df["low_data_built"])
    & df["RFD"].notna()
    & df["BFD"].notna()
)

valid = df.loc[valid_mask].copy()

valid["row"] = valid["row"].astype(int)
valid["col"] = valid["col"].astype(int)

valid = valid.sort_values(
    ["row", "col"]
).reset_index(drop=True)

print("\n========== INPUT AUDIT ==========")
print("Total cells:", len(df))
print("Valid cells:", len(valid))
print("Excluded cells:", len(df) - len(valid))


# ============================================================
# 3. BUILD ROOK ADJACENCY
# ============================================================

coordinate_lookup = {
    (int(r.row), int(r.col)): i
    for i, r in enumerate(valid.itertuples())
}

edges = []

for i, r in enumerate(valid.itertuples()):

    row = int(r.row)
    col = int(r.col)

    # East neighbour
    east = coordinate_lookup.get((row, col + 1))

    if east is not None:
        edges.append((i, east, "east"))

    # North neighbour
    north = coordinate_lookup.get((row + 1, col))

    if north is not None:
        edges.append((i, north, "north"))

print("\n========== ADJACENCY AUDIT ==========")
print("Rook edges:", len(edges))
print("East edges:", sum(e[2] == "east" for e in edges))
print("North edges:", sum(e[2] == "north" for e in edges))

assert len(valid) == 34
assert len(edges) == 54


# ============================================================
# 4. STANDARDIZE RFD AND BFD
# ============================================================

rfd = valid["RFD"].to_numpy(dtype=float)
bfd = valid["BFD"].to_numpy(dtype=float)

rfd_z = (rfd - np.mean(rfd)) / np.std(rfd, ddof=1)
bfd_z = (bfd - np.mean(bfd)) / np.std(bfd, ddof=1)

Z = np.column_stack([rfd_z, bfd_z])


# ============================================================
# 5. CALCULATE PRIMARY JMIS
# ============================================================

jmis = []

for i, j, orientation in edges:

    delta_rfd = Z[j, 0] - Z[i, 0]
    delta_bfd = Z[j, 1] - Z[i, 1]

    value = np.sqrt(
        0.5 * delta_rfd**2
        + 0.5 * delta_bfd**2
    )

    jmis.append(value)

jmis = np.array(jmis)

Q75 = np.quantile(jmis, 0.75)

high_interface = jmis >= Q75

print("\n========== JMIS AUDIT ==========")
print("Mean JMIS:", np.mean(jmis))
print("JMIS Q75:", Q75)
print("High interfaces:", np.sum(high_interface))

assert len(jmis) == 54
assert np.sum(high_interface) == 14


# ============================================================
# 6. SIX-SCENARIO SENSITIVITY ANALYSIS
# ============================================================

scenario_flags = []

for method in ["SD", "IQR"]:

    if method == "SD":

        zr = (
            rfd - np.mean(rfd)
        ) / np.std(rfd, ddof=1)

        zb = (
            bfd - np.mean(bfd)
        ) / np.std(bfd, ddof=1)

    else:

        zr = (
            rfd - np.median(rfd)
        ) / (
            np.quantile(rfd, 0.75)
            - np.quantile(rfd, 0.25)
        )

        zb = (
            bfd - np.median(bfd)
        ) / (
            np.quantile(bfd, 0.75)
            - np.quantile(bfd, 0.25)
        )

    for road_weight in [1/3, 1/2, 2/3]:

        building_weight = 1 - road_weight

        scenario_scores = []

        for i, j, _ in edges:

            dr = zr[j] - zr[i]
            db = zb[j] - zb[i]

            score = np.sqrt(
                road_weight * dr**2
                + building_weight * db**2
            )

            scenario_scores.append(score)

        scenario_scores = np.array(scenario_scores)

        threshold = np.quantile(
            scenario_scores, 0.75
        )

        scenario_flags.append(
            scenario_scores >= threshold
        )

scenario_flags = np.vstack(scenario_flags)

high_scenario_count = np.sum(
    scenario_flags, axis=0
)

persistent = high_scenario_count >= 5

print("\nPersistent interfaces:", np.sum(persistent))

assert np.sum(persistent) == 12


# ============================================================
# 7. CALCULATE CELL DEGREE AND LII
# ============================================================

n = len(valid)

degree = np.zeros(n, dtype=int)
lii_sum = np.zeros(n)

high_incidence = np.zeros(n, dtype=int)
persistent_incidence = np.zeros(n, dtype=int)

for k, (i, j, _) in enumerate(edges):

    degree[i] += 1
    degree[j] += 1

    lii_sum[i] += jmis[k]
    lii_sum[j] += jmis[k]

    if high_interface[k]:
        high_incidence[i] += 1
        high_incidence[j] += 1

    if persistent[k]:
        persistent_incidence[i] += 1
        persistent_incidence[j] += 1

lii = np.divide(
    lii_sum,
    degree,
    out=np.full(n, np.nan),
    where=degree > 0
)


# ============================================================
# 8. SIMILARITY DOMAIN DETECTION
# ============================================================

# Retain edges with JMIS <= Q75.
# Connected components are the similarity domains.

parent = list(range(n))


def find(x):

    if parent[x] != x:
        parent[x] = find(parent[x])

    return parent[x]


def union(a, b):

    ra = find(a)
    rb = find(b)

    if ra != rb:
        parent[rb] = ra


for k, (i, j, _) in enumerate(edges):

    if jmis[k] <= Q75:
        union(i, j)


components = {}

for i in range(n):

    root = find(i)

    components.setdefault(
        root, []
    ).append(i)


# Sort components by descending size.
ordered_components = sorted(
    components.values(),
    key=lambda members: (
        -len(members),
        min(members)
    )
)

domain = np.zeros(n, dtype=int)

for domain_id, members in enumerate(
    ordered_components, start=1
):

    for idx in members:
        domain[idx] = domain_id

print("\nSimilarity domains:", len(ordered_components))
print("Domain sizes:", [
    len(x) for x in ordered_components
])

assert len(ordered_components) == 7


# ============================================================
# 9. CONVERT CELL VALUES INTO 6x7 GRID
# ============================================================

def create_grid(values):

    grid = np.full(
        (GRID_ROWS, GRID_COLS),
        np.nan
    )

    for i, r in enumerate(valid.itertuples()):

        row = int(r.row)
        col = int(r.col)

        grid[row, col] = values[i]

    return grid


heatmaps = [

    (
        "01_RFD",
        "Road Fractal Dimension (RFD)",
        create_grid(rfd),
        "viridis",
        ".3f"
    ),

    (
        "02_BFD",
        "Building Fractal Dimension (BFD)",
        create_grid(bfd),
        "viridis",
        ".3f"
    ),

    (
        "03_LII",
        "Local Interface Intensity (LII)",
        create_grid(lii),
        "magma",
        ".2f"
    ),

    (
        "04_Degree",
        "Valid Rook-Neighbour Degree",
        create_grid(degree),
        "Blues",
        ".0f"
    ),

    (
        "05_High_Interface",
        "Incident High-Interface Count",
        create_grid(high_incidence),
        "Oranges",
        ".0f"
    ),

    (
        "06_Persistent_Interface",
        "Incident Persistent-Interface Count",
        create_grid(persistent_incidence),
        "Reds",
        ".0f"
    ),

    (
        "07_Similarity_Domains",
        "Similarity Domains at JMIS Q75",
        create_grid(domain),
        "tab10",
        ".0f"
    )
]


# ============================================================
# 10. HEATMAP DRAWING FUNCTION
# ============================================================

def draw_heatmap(ax, title, grid, cmap_name, fmt):

    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("#eeeeee")

    if "Similarity Domains" in title:

        image = ax.imshow(
            grid,
            origin="lower",
            cmap=cmap,
            vmin=0.5,
            vmax=len(ordered_components) + 0.5
        )

    else:

        image = ax.imshow(
            grid,
            origin="lower",
            cmap=cmap
        )

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            value = grid[row, col]

            if np.isnan(value):

                ax.add_patch(
                    Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        fill=False,
                        hatch="///",
                        edgecolor="gray",
                        linewidth=0.4
                    )
                )

            else:

                rgba = image.cmap(
                    image.norm(value)
                )

                luminance = (
                    0.2126 * rgba[0]
                    + 0.7152 * rgba[1]
                    + 0.0722 * rgba[2]
                )

                text_color = (
                    "black" if luminance > 0.57
                    else "white"
                )

                ax.text(
                    col,
                    row,
                    format(value, fmt),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=text_color
                )

    ax.set_title(title, pad=10)

    ax.set_xticks(
        range(GRID_COLS),
        [f"C{i}" for i in range(GRID_COLS)]
    )

    ax.set_yticks(
        range(GRID_ROWS),
        [f"R{i}" for i in range(GRID_ROWS)]
    )

    ax.set_xlabel("Grid Column (East →)")
    ax.set_ylabel("Grid Row (North →)")

    ax.set_xticks(
        np.arange(-0.5, GRID_COLS, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, GRID_ROWS, 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=1.2
    )

    ax.tick_params(
        which="minor",
        length=0
    )

    colorbar = plt.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.035
    )

    colorbar.ax.tick_params(
        labelsize=7
    )


# ============================================================
# 11. GENERATE INDIVIDUAL HEATMAPS
# ============================================================

for name, title, grid, cmap, fmt in heatmaps:

    fig, ax = plt.subplots(
        figsize=(8, 6),
        constrained_layout=True
    )

    draw_heatmap(
        ax,
        title,
        grid,
        cmap,
        fmt
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        dpi=400,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Generated:", name)


# ============================================================
# 12. GENERATE COMBINED HEATMAP ATLAS
# ============================================================

fig, axes = plt.subplots(
    4,
    2,
    figsize=(15, 20),
    constrained_layout=True
)

for ax, item in zip(
    axes.flat[:7],
    heatmaps
):

    name, title, grid, cmap, fmt = item

    draw_heatmap(
        ax,
        title,
        grid,
        cmap,
        fmt
    )


axes.flat[7].axis("off")

axes.flat[7].text(
    0.05,
    0.95,
    "KOLKATA MORPHOLOGICAL INTERFACE STUDY\n\n"
    f"Input cells: {len(df)}\n"
    f"Valid cells: {len(valid)}\n"
    f"Rook edges: {len(edges)}\n"
    f"Primary JMIS Q75: {Q75:.6f}\n"
    f"High interfaces: {np.sum(high_interface)}\n"
    f"Persistent interfaces: {np.sum(persistent)}\n"
    f"Similarity domains: {len(ordered_components)}\n\n"
    "Hatched cells = excluded from paired analysis.\n\n"
    "LII = mean JMIS over valid rook neighbours.\n"
    "Interface incidence maps show edge counts per cell.\n"
    "Domain IDs are categorical, not ordinal measurements.",
    va="top",
    fontsize=12,
    linespacing=1.6
)

fig.suptitle(
    "Kolkata 500m Grid - Spatial Heatmap Atlas",
    fontsize=17
)

fig.savefig(
    OUTPUT_DIR / "Kolkata_JMIS_Heatmap_Atlas.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "Kolkata_JMIS_Heatmap_Atlas.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 13. EXPORT CELL-LEVEL METRICS
# ============================================================

cell_metrics = valid[
    ["grid_id", "row", "col", "RFD", "BFD"]
].copy()

cell_metrics["degree"] = degree
cell_metrics["LII"] = lii

cell_metrics["high_interface_incidence"] = (
    high_incidence
)

cell_metrics["persistent_interface_incidence"] = (
    persistent_incidence
)

cell_metrics["similarity_domain"] = domain

cell_metrics.to_csv(
    OUTPUT_DIR / "heatmap_cell_metrics.csv",
    index=False
)


# ============================================================
# 14. EXPORT SUMMARY
# ============================================================

summary = pd.DataFrame({

    "Metric": [
        "Input cells",
        "Valid cells",
        "Rook edges",
        "Primary JMIS Q75",
        "High interfaces",
        "Persistent interfaces",
        "Similarity domains"
    ],

    "Value": [
        len(df),
        len(valid),
        len(edges),
        Q75,
        int(np.sum(high_interface)),
        int(np.sum(persistent)),
        len(ordered_components)
    ]

})

summary.to_csv(
    OUTPUT_DIR / "heatmap_summary.csv",
    index=False
)


# ============================================================
# 15. FINAL VALIDATION
# ============================================================

print("\n========== FINAL HEATMAP AUDIT ==========")

print("Valid cells:", len(valid))
print("Rook edges:", len(edges))
print("JMIS Q75:", round(Q75, 6))
print("High interfaces:", np.sum(high_interface))
print("Persistent interfaces:", np.sum(persistent))
print("Similarity domains:", len(ordered_components))

print("\nAll heatmaps generated successfully.")

print("Output directory:", OUTPUT_DIR.resolve())
