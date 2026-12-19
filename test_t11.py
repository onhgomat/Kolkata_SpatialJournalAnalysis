
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr


DATA_FILE = "Data_master_500m.csv"
JMIS_FILE = "jmis_edge_results.csv"
HIGH_FILE = "jmis_high_interfaces_q75.csv"
PERSISTENCE_FILE = "jmis_persistence_all_edges.csv"

EXPECTED = {
    "valid_cells": 34,
    "interfaces": 54,
    "pearson": 0.958,
    "spearman": 0.925,
    "density_q75": 0.9193,
    "overlap": 13,
    "jaccard": 0.867,
    "persistent_overlap": 12,
}


def to_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def edge_key(df):
    return df.apply(
        lambda row: tuple(
            sorted((str(row["cell_1"]), str(row["cell_2"])))
        ),
        axis=1,
    )


def main():

    print("=" * 65)
    print("T11: TWO-LAYER DENSITY BENCHMARK")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    data = pd.read_csv(DATA_FILE)
    jmis = pd.read_csv(JMIS_FILE)
    high = pd.read_csv(HIGH_FILE)
    persistence = pd.read_csv(PERSISTENCE_FILE)

    # --------------------------------------------------------
    # 2. VALIDATE INPUT
    # --------------------------------------------------------

    required = [
        "grid_id",
        "RFD",
        "BFD",
        "road_length_m",
        "built_fraction",
        "low_data_road",
        "low_data_built",
    ]

    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing column: {col}")

    valid = data[
        (~to_bool(data["low_data_road"]))
        & (~to_bool(data["low_data_built"]))
        & data["RFD"].notna()
        & data["BFD"].notna()
    ].copy()

    for col in ["road_length_m", "built_fraction"]:
        valid[col] = pd.to_numeric(
            valid[col], errors="coerce"
        )

    valid = valid[
        valid["road_length_m"].notna()
        & valid["built_fraction"].notna()
    ].copy()

    if valid["grid_id"].duplicated().any():
        raise ValueError("Duplicate grid IDs detected.")

    if len(valid) != 34:
        raise ValueError(
            f"Expected 34 valid cells, found {len(valid)}"
        )

    print("\n1. VALID-CELL FILTERING")
    print("-" * 65)
    print("Total cells:", len(data))
    print("Valid cells:", len(valid))
    print("Result: PASS")

    # --------------------------------------------------------
    # 3. CALCULATE ROAD DENSITY
    # --------------------------------------------------------

    # 500m x 500m = 0.25 km².
    # road_length_m / 1000 / 0.25 = road_length_m / 250.

    valid["road_density_km_km2"] = (
        valid["road_length_m"] / 250.0
    )

    if (valid["road_density_km_km2"] <= 0).any():
        raise ValueError(
            "Non-positive road density found; log undefined."
        )

    valid["log_road_density"] = np.log(
        valid["road_density_km_km2"]
    )

    # --------------------------------------------------------
    # 4. STANDARDIZE BOTH DENSITY VARIABLES
    # --------------------------------------------------------

    valid["road_density_z"] = (
        valid["log_road_density"]
        - valid["log_road_density"].mean()
    ) / valid["log_road_density"].std(ddof=1)

    valid["built_fraction_z"] = (
        valid["built_fraction"]
        - valid["built_fraction"].mean()
    ) / valid["built_fraction"].std(ddof=1)

    if not np.isfinite(
        valid[
            ["road_density_z", "built_fraction_z"]
        ].to_numpy()
    ).all():
        raise ValueError("Invalid standardized density values.")

    density_map = valid.set_index("grid_id")

    print("\n2. DENSITY VARIABLE CONSTRUCTION")
    print("-" * 65)
    print("Road density: road_length_m / 250")
    print("Transformation: natural logarithm")
    print("Second variable: built_fraction")
    print("Standardization: sample SD (ddof=1)")
    print("Density layers: 2")

    # --------------------------------------------------------
    # 5. VALIDATE ROOK EDGES
    # --------------------------------------------------------

    if len(jmis) != 54:
        raise ValueError(
            f"Expected 54 edges, found {len(jmis)}"
        )

    if jmis.duplicated(["cell_1", "cell_2"]).any():
        raise ValueError("Duplicate JMIS edges detected.")

    all_endpoints = (
        set(jmis["cell_1"]) | set(jmis["cell_2"])
    )

    missing = all_endpoints - set(density_map.index)

    if missing:
        raise ValueError(
            f"Missing density data for cells: {missing}"
        )

    # --------------------------------------------------------
    # 6. CALCULATE TWO-LAYER DENSITY EDGE SCORE
    # --------------------------------------------------------

    jmis = jmis.copy()

    road_differences = []
    building_differences = []
    density_scores = []

    for _, edge in jmis.iterrows():

        a = density_map.loc[edge["cell_1"]]
        b = density_map.loc[edge["cell_2"]]

        delta_road = (
            a["road_density_z"] - b["road_density_z"]
        )

        delta_building = (
            a["built_fraction_z"] - b["built_fraction_z"]
        )

        score = np.sqrt(
            0.5 * delta_road ** 2
            + 0.5 * delta_building ** 2
        )

        road_differences.append(delta_road)
        building_differences.append(delta_building)
        density_scores.append(score)

    jmis["delta_road_density_z"] = road_differences
    jmis["delta_built_fraction_z"] = building_differences
    jmis["density_score"] = density_scores

    if not np.isfinite(jmis["density_score"]).all():
        raise ValueError("Invalid density edge scores.")

    print("\n3. EDGE-LEVEL DENSITY SCORES")
    print("-" * 65)
    print("Interfaces evaluated:", len(jmis))
    print(
        "Mean density score:",
        round(jmis["density_score"].mean(), 6)
    )

    # --------------------------------------------------------
    # 7. CORRELATIONS
    # --------------------------------------------------------

    pearson = pearsonr(
        jmis["JMIS"],
        jmis["density_score"]
    ).statistic

    spearman = spearmanr(
        jmis["JMIS"],
        jmis["density_score"]
    ).statistic

    print("\n4. CORRELATION ANALYSIS")
    print("-" * 65)
    print(f"Pearson:  {pearson:.6f}")
    print(f"Spearman: {spearman:.6f}")

    # --------------------------------------------------------
    # 8. TOP-QUARTILE DENSITY INTERFACES
    # --------------------------------------------------------

    density_q75 = jmis["density_score"].quantile(0.75)

    jmis["high_density"] = (
        jmis["density_score"] >= density_q75
    )

    density_high = jmis[jmis["high_density"]].copy()

    if len(high) != 14:
        raise ValueError(
            f"Expected 14 high JMIS edges, found {len(high)}"
        )

    density_keys = set(edge_key(density_high))
    fractal_keys = set(edge_key(high))

    intersection = density_keys & fractal_keys
    union = density_keys | fractal_keys

    overlap = len(intersection)
    jaccard = overlap / len(union)

    print("\n5. TOP-QUARTILE OVERLAP")
    print("-" * 65)
    print(f"Density Q75: {density_q75:.6f}")
    print("High-density edges:", len(density_keys))
    print("High-JMIS edges:", len(fractal_keys))
    print("Intersection:", overlap)
    print("Union:", len(union))
    print(f"Jaccard: {jaccard:.6f}")

    # --------------------------------------------------------
    # 9. PERSISTENCE AGREEMENT
    # --------------------------------------------------------

    persistent = persistence[
        to_bool(persistence["persistent_high"])
    ].copy()

    persistent_keys = set(edge_key(persistent))

    persistent_overlap = len(
        persistent_keys & density_keys
    )

    print("\n6. PERSISTENCE AGREEMENT")
    print("-" * 65)
    print("Persistent fractal edges:", len(persistent_keys))
    print(
        "Also high under density:",
        persistent_overlap
    )

    # --------------------------------------------------------
    # 10. EDGE DIFFERENCES
    # --------------------------------------------------------

    print("\n7. FRACTAL-ONLY EDGES")

    fractal_only = fractal_keys - density_keys

    for edge in sorted(fractal_only):
        print(edge)

    print("\n8. DENSITY-ONLY EDGES")

    density_only = density_keys - fractal_keys

    for edge in sorted(density_only):
        print(edge)

    # --------------------------------------------------------
    # 11. SAVE RESULTS
    # --------------------------------------------------------

    jmis.to_csv(
        "t11_density_edge_results.csv",
        index=False
    )

    summary = pd.DataFrame([
        ("valid_cells", len(valid), 34),
        ("interfaces", len(jmis), 54),
        ("pearson", pearson, 0.958),
        ("spearman", spearman, 0.925),
        ("density_q75", density_q75, 0.9193),
        ("overlap", overlap, 13),
        ("jaccard", jaccard, 0.867),
        ("persistent_overlap", persistent_overlap, 12),
    ], columns=["metric", "actual", "reference"])

    summary.to_csv(
        "t11_density_benchmark_summary.csv",
        index=False
    )

    print("\n9. OUTPUT FILES")
    print("-" * 65)
    print("t11_density_edge_results.csv")
    print("t11_density_benchmark_summary.csv")

    print("\n" + "=" * 65)
    print("T11 DIAGNOSTIC COMPLETED")
    print("=" * 65)

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
