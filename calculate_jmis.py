
import numpy as np
import pandas as pd


def calculate_jmis(
    delta_rfd,
    delta_bfd,
    road_weight=0.5,
    building_weight=0.5,
):
    """Calculate weighted Euclidean contrast between two cells."""

    weights = np.array(
        [road_weight, building_weight],
        dtype=float,
    )

    if not np.isfinite(weights).all():
        raise ValueError("JMIS weights must be finite.")

    if (weights < 0).any():
        raise ValueError("JMIS weights cannot be negative.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("JMIS weights must sum to 1.")

    delta_rfd = np.asarray(delta_rfd, dtype=float)
    delta_bfd = np.asarray(delta_bfd, dtype=float)

    if not np.isfinite(delta_rfd).all():
        raise ValueError("RFD differences must be finite.")

    if not np.isfinite(delta_bfd).all():
        raise ValueError("BFD differences must be finite.")

    return np.sqrt(
        road_weight * delta_rfd**2
        + building_weight * delta_bfd**2
    )


def calculate_road_contribution(delta_rfd, delta_bfd):
    """Calculate the numerical road-layer contribution."""

    road_squared = np.asarray(delta_rfd, dtype=float) ** 2
    building_squared = np.asarray(delta_bfd, dtype=float) ** 2

    denominator = road_squared + building_squared

    return np.divide(
        road_squared,
        denominator,
        out=np.full(np.shape(denominator), 0.5, dtype=float),
        where=denominator != 0,
    )


def main():
    cells = pd.read_csv("valid_standardized_cells.csv")
    edges = pd.read_csv("rook_adjacency_edges.csv")

    values = cells.set_index("grid_id")[["RFD_z", "BFD_z"]]

    results = edges.copy()

    results = results.join(
        values.rename(columns={
            "RFD_z": "RFD_z_1",
            "BFD_z": "BFD_z_1",
        }),
        on="cell_1",
    )

    results = results.join(
        values.rename(columns={
            "RFD_z": "RFD_z_2",
            "BFD_z": "BFD_z_2",
        }),
        on="cell_2",
    )

    if results[
        ["RFD_z_1", "BFD_z_1", "RFD_z_2", "BFD_z_2"]
    ].isna().any().any():
        raise ValueError(
            "Missing standardized cell values found for an interface."
        )

    # Signed changes: cell_2 minus cell_1
    results["delta_RFD_z"] = (
        results["RFD_z_2"] - results["RFD_z_1"]
    )

    results["delta_BFD_z"] = (
        results["BFD_z_2"] - results["BFD_z_1"]
    )

    # Squared changes
    results["road_squared_change"] = (
        results["delta_RFD_z"] ** 2
    )

    results["building_squared_change"] = (
        results["delta_BFD_z"] ** 2
    )

    # Primary JMIS: equal weights
    results["JMIS"] = calculate_jmis(
        results["delta_RFD_z"],
        results["delta_BFD_z"],
        road_weight=0.5,
        building_weight=0.5,
    )

    # Road contribution
    results["road_contribution"] = calculate_road_contribution(
        results["delta_RFD_z"],
        results["delta_BFD_z"],
    )

    # Interface classification
    results["interface_type"] = np.select(
        [
            results["road_contribution"] >= 2 / 3,
            results["road_contribution"] <= 1 / 3,
        ],
        [
            "Road-dominant",
            "Building-dominant",
        ],
        default="Balanced",
    )

    results.to_csv("jmis_edge_results.csv", index=False)

    print("Total interfaces:", len(results))
    print("Missing JMIS values:", results["JMIS"].isna().sum())

    print("\nJMIS summary:")
    print(results["JMIS"].describe().round(6))

    print("\nInterface classifications:")
    print(results["interface_type"].value_counts())

    print("\nFirst 10 JMIS interfaces:")
    print(
        results[
            [
                "cell_1",
                "cell_2",
                "orientation",
                "delta_RFD_z",
                "delta_BFD_z",
                "JMIS",
                "road_contribution",
                "interface_type",
            ]
        ].head(10).round(5).to_string(index=False)
    )

    print("\nSaved: jmis_edge_results.csv")


if __name__ == "__main__":
    main()
