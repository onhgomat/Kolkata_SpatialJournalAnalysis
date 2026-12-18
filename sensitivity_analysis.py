import numpy as np
import pandas as pd

cells = pd.read_csv("Data_master_500m.csv")
edges = pd.read_csv("rook_adjacency_edges.csv")

def to_bool(s):
    return s.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )

# Retain only cells with valid paired RFD and BFD
valid = cells[
    (~to_bool(cells["low_data_road"]))
    & (~to_bool(cells["low_data_built"]))
    & cells["RFD"].notna()
    & cells["BFD"].notna()
].copy()

# Define six sensitivity scenarios
scenarios = [
    ("S1_SD_road_1_3", "SD", 1/3),
    ("S2_SD_equal", "SD", 1/2),
    ("S3_SD_road_2_3", "SD", 2/3),
    ("S4_IQR_road_1_3", "IQR", 1/3),
    ("S5_IQR_equal", "IQR", 1/2),
    ("S6_IQR_road_2_3", "IQR", 2/3),
]

# Standardize both dimensions
standardized = {}

for method in ["SD", "IQR"]:
    z = pd.DataFrame(index=valid["grid_id"])

    for variable in ["RFD", "BFD"]:
        x = valid.set_index("grid_id")[variable]

        if method == "SD":
            scale = x.std(ddof=1)
            center = x.mean()
        else:
            scale = x.quantile(0.75) - x.quantile(0.25)
            center = x.median()

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                f"Invalid {method} scale for {variable}: {scale}"
            )

        z[variable + "_z"] = (x - center) / scale

    standardized[method] = z

# Calculate JMIS and Q75 separately for each scenario
all_results = []
scenario_summary = []

for scenario, method, road_weight in scenarios:
    building_weight = 1 - road_weight
    z = standardized[method]

    result = edges.copy()

    result = result.join(
        z.rename(columns={
            "RFD_z": "RFD_z_1",
            "BFD_z": "BFD_z_1"
        }),
        on="cell_1"
    )

    result = result.join(
        z.rename(columns={
            "RFD_z": "RFD_z_2",
            "BFD_z": "BFD_z_2"
        }),
        on="cell_2"
    )

    if result[["RFD_z_1", "BFD_z_1",
               "RFD_z_2", "BFD_z_2"]].isna().any().any():
        raise ValueError("An edge endpoint has missing standardized data.")

    dr = result["RFD_z_2"] - result["RFD_z_1"]
    db = result["BFD_z_2"] - result["BFD_z_1"]

    result["JMIS"] = np.sqrt(
        road_weight * dr**2
        + building_weight * db**2
    )

    threshold = result["JMIS"].quantile(0.75)
    result["high_interface"] = result["JMIS"] >= threshold

    result["scenario"] = scenario
    result["standardization"] = method
    result["road_weight"] = road_weight
    result["building_weight"] = building_weight
    result["Q75"] = threshold

    all_results.append(result)

    scenario_summary.append({
        "scenario": scenario,
        "standardization": method,
        "road_weight": road_weight,
        "building_weight": building_weight,
        "Q75": threshold,
        "high_interfaces": int(result["high_interface"].sum())
    })

# Combine all scenario results
combined = pd.concat(all_results, ignore_index=True)
summary = pd.DataFrame(scenario_summary)

# Count how often each edge is classified as high
persistence = (
    combined.groupby(["cell_1", "cell_2", "orientation"])
    .agg(
        high_scenarios=("high_interface", "sum"),
        mean_JMIS=("JMIS", "mean"),
        min_JMIS=("JMIS", "min"),
        max_JMIS=("JMIS", "max")
    )
    .reset_index()
)

persistence["persistent_high"] = (
    persistence["high_scenarios"] >= 5
)

persistent = persistence[
    persistence["persistent_high"]
].sort_values(
    ["high_scenarios", "mean_JMIS"],
    ascending=False
)

# Save outputs
combined.to_csv("jmis_six_scenario_results.csv", index=False)
summary.to_csv("jmis_scenario_summary.csv", index=False)
persistence.to_csv("jmis_persistence_all_edges.csv", index=False)
persistent.to_csv("jmis_persistent_high_interfaces.csv", index=False)

print("Valid cells:", len(valid))
print("Interfaces:", len(edges))
print("Scenarios:", len(scenarios))

print("\nScenario summary:")
print(summary.round(6).to_string(index=False))

print("\nPersistence frequency:")
print(persistence["high_scenarios"].value_counts().sort_index().to_string())

print("\nPersistent high-interface boundaries:")
if len(persistent):
    print(persistent.round(5).to_string(index=False))
else:
    print("No interfaces selected in at least 5 of 6 scenarios.")

print("\nSaved files:")
print("jmis_six_scenario_results.csv")
print("jmis_scenario_summary.csv")
print("jmis_persistence_all_edges.csv")
print("jmis_persistent_high_interfaces.csv")
