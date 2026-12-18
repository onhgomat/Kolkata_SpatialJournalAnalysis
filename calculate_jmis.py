import numpy as np
import pandas as pd

cells = pd.read_csv("valid_standardized_cells.csv")
edges = pd.read_csv("rook_adjacency_edges.csv")

# Create a lookup for standardized cell values
values = cells.set_index("grid_id")[["RFD_z", "BFD_z"]]

# Attach values for both cells of every interface
results = edges.copy()

results = results.join(
    values.rename(columns={
        "RFD_z": "RFD_z_1",
        "BFD_z": "BFD_z_1"
    }),
    on="cell_1"
)

results = results.join(
    values.rename(columns={
        "RFD_z": "RFD_z_2",
        "BFD_z": "BFD_z_2"
    }),
    on="cell_2"
)

# Signed changes: cell_2 minus cell_1
results["delta_RFD_z"] = results["RFD_z_2"] - results["RFD_z_1"]
results["delta_BFD_z"] = results["BFD_z_2"] - results["BFD_z_1"]

# Squared changes
results["road_squared_change"] = results["delta_RFD_z"] ** 2
results["building_squared_change"] = results["delta_BFD_z"] ** 2

# Primary JMIS: equal road and building weights
results["JMIS"] = np.sqrt(
    0.5 * results["road_squared_change"]
    + 0.5 * results["building_squared_change"]
)

# Road contribution
denominator = (
    results["road_squared_change"]
    + results["building_squared_change"]
)

results["road_contribution"] = np.divide(
    results["road_squared_change"],
    denominator,
    out=np.full(len(results), 0.5),
    where=denominator != 0
)

# Interface classification
results["interface_type"] = np.select(
    [
        results["road_contribution"] >= 2/3,
        results["road_contribution"] <= 1/3
    ],
    [
        "Road-dominant",
        "Building-dominant"
    ],
    default="Balanced"
)

# Save complete interface-level results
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
            "interface_type"
        ]
    ].head(10).round(5).to_string(index=False)
)

print("\nSaved: jmis_edge_results.csv")
