
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT
SKATER_DIR = ROOT / "skater_results"
OUTPUT_DIR = ROOT / "skater_journal_heatmaps"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = INPUT_DIR / "Data_master_500m.csv"
STANDARDIZED_FILE = INPUT_DIR / "valid_standardized_cells.csv"

DPI = 600
K_VALUES = [2, 3, 4, 5, 6]

# Categorical palette for SKATER clusters.
CLUSTER_COLORS = [
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
    "#AA3377",
]

CONTINUOUS_CMAP = "RdYlBu_r"


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_inputs():

    required_files = [
        MASTER_FILE,
        STANDARDIZED_FILE,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")

    master = pd.read_csv(MASTER_FILE)
    standardized = pd.read_csv(STANDARDIZED_FILE)

    required_master = {"grid_id", "row", "col"}
    required_standardized = {
        "grid_id", "row", "col", "RFD_z", "BFD_z"
    }

    if not required_master.issubset(master.columns):
        raise ValueError("Required columns missing from Data_master_500m.csv")

    if not required_standardized.issubset(standardized.columns):
        raise ValueError(
            "Required columns missing from valid_standardized_cells.csv"
        )

    for df in [master, standardized]:
        df["row"] = pd.to_numeric(df["row"], errors="raise").astype(int)
        df["col"] = pd.to_numeric(df["col"], errors="raise").astype(int)

        if df["grid_id"].duplicated().any():
            raise ValueError("Duplicate grid_id detected.")

    if len(master) != 42:
        raise ValueError(
            f"Expected 42 master grid cells, found {len(master)}."
        )

    if len(standardized) != 34:
        raise ValueError(
            f"Expected 34 valid standardized cells, found {len(standardized)}."
        )

    if not set(standardized["grid_id"]).issubset(set(master["grid_id"])):
        raise ValueError("Standardized cells do not match master grid.")

    return master, standardized


# ============================================================
# GRID CONFIGURATION
# ============================================================

def prepare_grid(master):

    nrows = int(master["row"].max()) + 1
    ncols = int(master["col"].max()) + 1

    return nrows, ncols


def make_grid_array(master, values, nrows, ncols):

    array = np.full((nrows, ncols), np.nan)

    merged = master[["grid_id", "row", "col"]].merge(
        values[["grid_id", "value"]],
        on="grid_id",
        how="left",
        validate="one_to_one"
    )

    for _, item in merged.iterrows():

        r = int(item["row"])
        c = int(item["col"])

        if pd.notna(item["value"]):
            array[r, c] = float(item["value"])

    return array


# ============================================================
# COMMON MAP FORMATTING
# ============================================================

def format_map_axis(ax, nrows, ncols, title):

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    ax.set_xticks(np.arange(ncols))
    ax.set_yticks(np.arange(nrows))

    ax.set_xticklabels(np.arange(ncols), fontsize=8)
    ax.set_yticklabels(np.arange(nrows), fontsize=8)

    ax.set_xlabel("Grid Column", fontsize=10)
    ax.set_ylabel("Grid Row", fontsize=10)

    ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)

    ax.grid(
        which="minor",
        color="black",
        linestyle="-",
        linewidth=0.65
    )

    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlim(-0.5, ncols - 0.5)
    ax.set_ylim(nrows - 0.5, -0.5)

    ax.set_aspect("equal")


def save_figure(fig, name):

    png_path = OUTPUT_DIR / f"{name}.png"
    pdf_path = OUTPUT_DIR / f"{name}.pdf"

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        pdf_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {png_path.name}")
    print(f"Saved: {pdf_path.name}")


# ============================================================
# SKATER CLUSTER HEATMAPS
# ============================================================

def create_cluster_heatmap(
    master,
    assignment,
    k,
    nrows,
    ncols
):

    if "skater_cluster" not in assignment.columns:
        raise ValueError(
            f"skater_cluster missing in assignment file for k={k}"
        )

    if assignment["grid_id"].duplicated().any():
        raise ValueError(f"Duplicate assignments found for k={k}")

    assignment["skater_cluster"] = pd.to_numeric(
        assignment["skater_cluster"],
        errors="raise"
    ).astype(int)

    observed = set(assignment["skater_cluster"].unique())
    expected = set(range(k))

    if observed != expected:
        raise ValueError(
            f"k={k}: expected cluster IDs {expected}, found {observed}"
        )

    if len(assignment) != 34:
        raise ValueError(
            f"k={k}: expected 34 assignments, found {len(assignment)}"
        )

    values = assignment[["grid_id", "skater_cluster"]].rename(
        columns={"skater_cluster": "value"}
    )

    array = make_grid_array(master, values, nrows, ncols)

    cmap = ListedColormap(CLUSTER_COLORS[:k])
    cmap.set_bad("#E6E6E6")

    bounds = np.arange(-0.5, k + 0.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(10, 7))

    image = ax.imshow(
        np.ma.masked_invalid(array),
        cmap=cmap,
        norm=norm,
        interpolation="none",
        origin="upper"
    )

    format_map_axis(
        ax,
        nrows,
        ncols,
        f"SKATER Spatial Clustering (k={k})"
    )

    # Annotate valid cluster assignments.
    for r in range(nrows):
        for c in range(ncols):

            value = array[r, c]

            if np.isfinite(value):
                ax.text(
                    c,
                    r,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold"
                )

    legend_handles = [
        Patch(
            facecolor=CLUSTER_COLORS[i],
            edgecolor="black",
            label=f"Cluster {i}"
        )
        for i in range(k)
    ]

    legend_handles.append(
        Patch(
            facecolor="#E6E6E6",
            edgecolor="black",
            label="Excluded / Missing"
        )
    )

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=min(k + 1, 4),
        frameon=False
    )

    fig.suptitle(
        "Kolkata Urban Morphological Regionalisation",
        fontsize=15,
        fontweight="bold",
        y=0.98
    )

    fig.tight_layout()

    save_figure(fig, f"SKATER_Cluster_Heatmap_k{k}")

    return array


# ============================================================
# RFD / BFD CONTINUOUS HEATMAPS
# ============================================================

def create_dimension_heatmap(
    master,
    standardized,
    column,
    title,
    filename,
    nrows,
    ncols
):

    values = standardized[["grid_id", column]].rename(
        columns={column: "value"}
    )

    array = make_grid_array(master, values, nrows, ncols)

    finite = array[np.isfinite(array)]

    if len(finite) == 0:
        raise ValueError(f"No valid observations for {column}")

    limit = max(abs(finite.min()), abs(finite.max()))

    norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0,
        vmax=limit
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    image = ax.imshow(
        np.ma.masked_invalid(array),
        cmap=CONTINUOUS_CMAP,
        norm=norm,
        interpolation="none",
        origin="upper"
    )

    format_map_axis(ax, nrows, ncols, title)

    for r in range(nrows):
        for c in range(ncols):

            value = array[r, c]

            if np.isfinite(value):
                ax.text(
                    c,
                    r,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7
                )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    colorbar.set_label(
        "Standardized value (z-score)",
        fontsize=9
    )

    fig.tight_layout()

    save_figure(fig, filename)

    return array


# ============================================================
# COMBINED JOURNAL FIGURE
# ============================================================

def create_combined_figure(
    master,
    standardized,
    cluster_arrays,
    rfd_array,
    bfd_array,
    nrows,
    ncols
):

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(17, 15)
    )

    axes = axes.flatten()

    # Five SKATER cluster panels.
    for index, k in enumerate(K_VALUES):

        array = cluster_arrays[k]

        cmap = ListedColormap(CLUSTER_COLORS[:k])
        cmap.set_bad("#E6E6E6")

        norm = BoundaryNorm(
            np.arange(-0.5, k + 0.5, 1),
            cmap.N
        )

        axes[index].imshow(
            np.ma.masked_invalid(array),
            cmap=cmap,
            norm=norm,
            origin="upper",
            interpolation="none"
        )

        format_map_axis(
            axes[index],
            nrows,
            ncols,
            f"SKATER k={k}"
        )

    # RFD panel.
    for ax, array, title in [
        (axes[5], rfd_array, "Standardized RFD"),
        (axes[6], bfd_array, "Standardized BFD")
    ]:

        finite = array[np.isfinite(array)]
        limit = max(abs(finite.min()), abs(finite.max()))

        im = ax.imshow(
            np.ma.masked_invalid(array),
            cmap=CONTINUOUS_CMAP,
            norm=TwoSlopeNorm(
                vmin=-limit,
                vcenter=0,
                vmax=limit
            ),
            origin="upper",
            interpolation="none"
        )

        format_map_axis(ax, nrows, ncols, title)

        fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

    # Remaining two panels are intentionally unused.
    axes[7].axis("off")
    axes[8].axis("off")

    fig.suptitle(
        "Kolkata: SKATER Clustering and Morphological Dimensions",
        fontsize=17,
        fontweight="bold",
        y=0.995
    )

    fig.tight_layout(rect=[0, 0, 1, 0.975])

    save_figure(
        fig,
        "SKATER_Combined_Journal_Heatmap"
    )


# ============================================================
# FIGURE METADATA
# ============================================================

def save_metadata():

    records = []

    for k in K_VALUES:

        records.append({
            "figure": f"SKATER_Cluster_Heatmap_k{k}",
            "description": f"SKATER spatial clusters for k={k}",
            "observations": 34,
            "grid_cells": 42,
            "format": "PNG and PDF",
            "dpi": DPI
        })

    records.extend([
        {
            "figure": "SKATER_RFD_Heatmap",
            "description": "Standardized Road Fractal Dimension",
            "observations": 34,
            "grid_cells": 42,
            "format": "PNG and PDF",
            "dpi": DPI
        },
        {
            "figure": "SKATER_BFD_Heatmap",
            "description": "Standardized Building Fractal Dimension",
            "observations": 34,
            "grid_cells": 42,
            "format": "PNG and PDF",
            "dpi": DPI
        },
        {
            "figure": "SKATER_Combined_Journal_Heatmap",
            "description": "Five SKATER configurations and two dimension maps",
            "observations": 34,
            "grid_cells": 42,
            "format": "PNG and PDF",
            "dpi": DPI
        }
    ])

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "figure_metadata.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SKATER JOURNAL HEATMAP GENERATION")
    print("=" * 65)

    master, standardized = load_inputs()

    nrows, ncols = prepare_grid(master)

    print(f"Master grid cells: {len(master)}")
    print(f"Valid standardized cells: {len(standardized)}")
    print(f"Grid dimensions: {nrows} rows x {ncols} columns")

    cluster_arrays = {}

    # Five cluster maps.
    for k in K_VALUES:

        assignment_file = (
            SKATER_DIR / f"skater_assignments_k{k}.csv"
        )

        if not assignment_file.exists():
            raise FileNotFoundError(assignment_file)

        assignment = pd.read_csv(assignment_file)

        if not set(assignment["grid_id"]).issubset(
            set(master["grid_id"])
        ):
            raise ValueError(f"Unknown grid IDs in k={k} assignments")

        print(f"\nGenerating SKATER k={k} heatmap...")

        cluster_arrays[k] = create_cluster_heatmap(
            master,
            assignment,
            k,
            nrows,
            ncols
        )

    # Standardized RFD.
    print("\nGenerating RFD heatmap...")

    rfd_array = create_dimension_heatmap(
        master,
        standardized,
        "RFD_z",
        "Standardized Road Fractal Dimension (RFD)",
        "SKATER_RFD_Heatmap",
        nrows,
        ncols
    )

    # Standardized BFD.
    print("\nGenerating BFD heatmap...")

    bfd_array = create_dimension_heatmap(
        master,
        standardized,
        "BFD_z",
        "Standardized Building Fractal Dimension (BFD)",
        "SKATER_BFD_Heatmap",
        nrows,
        ncols
    )

    # Combined figure.
    print("\nGenerating combined journal figure...")

    create_combined_figure(
        master,
        standardized,
        cluster_arrays,
        rfd_array,
        bfd_array,
        nrows,
        ncols
    )

    save_metadata()

    print("\n" + "=" * 65)
    print("HEATMAP GENERATION COMPLETED")
    print("=" * 65)

    print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")

    files = sorted(OUTPUT_DIR.iterdir())

    for file in files:
        print(f"{file.name:45s} {file.stat().st_size:>10,} bytes")

    print(f"\nTotal output files: {len(files)}")


if __name__ == "__main__":
    main()
