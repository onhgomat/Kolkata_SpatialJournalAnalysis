import pandas as pd

# Load the valid standardized cells and calculated interfaces
cells = pd.read_csv("valid_standardized_cells.csv")
edges = pd.read_csv("jmis_edge_results.csv")

# Calculate incident JMIS totals and valid-neighbour degree
endpoint_1 = edges.groupby("cell_1")["JMIS"].agg(
    incident_jmis_sum="sum",
    degree="count"
)

endpoint_2 = edges.groupby("cell_2")["JMIS"].agg(
    incident_jmis_sum="sum",
    degree="count"
)

# Combine contributions from both endpoints
node_stats = pd.concat([endpoint_1, endpoint_2])
node_stats = node_stats.groupby(level=0).sum()

# Attach results to all valid cells
results = cells.merge(
    node_stats,
    left_on="grid_id",
    right_index=True,
    how="left"
)

results["degree"] = results["degree"].fillna(0).astype(int)
results["incident_jmis_sum"] = results["incident_jmis_sum"].fillna(0)

# Calculate average interface intensity
results["LII"] = (
    results["incident_jmis_sum"]
    / results["degree"].replace(0, float("nan"))
)

# Save cell-level results
results.to_csv("lii_cell_results.csv", index=False)

print("Total valid cells:", len(results))
print("Cells with zero degree:", (results["degree"] == 0).sum())
print("Total graph degree:", results["degree"].sum())
print("Expected total graph degree:", 2 * len(edges))

print("\nLII summary:")
print(results["LII"].describe().round(6))

print("\nHighest LII cells:")
print(
    results.nlargest(10, "LII")[
        ["grid_id", "degree", "incident_jmis_sum", "LII"]
    ].round(5).to_string(index=False)
)

print("\nSaved: lii_cell_results.csv")
