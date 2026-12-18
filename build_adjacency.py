import pandas as pd

df = pd.read_csv("Data_master_500m.csv")

def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )

road_fail = to_bool(df["low_data_road"])
building_fail = to_bool(df["low_data_built"])

valid = df[
    (~road_fail)
    & (~building_fail)
    & df["RFD"].notna()
    & df["BFD"].notna()
].copy()

valid["row"] = valid["row"].astype(int)
valid["col"] = valid["col"].astype(int)

lookup = {
    (int(r.row), int(r.col)): r.grid_id
    for r in valid.itertuples()
}

edges = []

for (row, col), grid_id in lookup.items():

    # Eastward neighbour
    east = (row, col + 1)

    if east in lookup:
        edges.append((grid_id, lookup[east], "east"))

    # Northward neighbour
    north = (row + 1, col)

    if north in lookup:
        edges.append((grid_id, lookup[north], "north"))

edge_df = pd.DataFrame(
    edges,
    columns=["cell_1", "cell_2", "orientation"]
)

print("Valid cells:", len(valid))
print("Rook adjacency edges:", len(edge_df))
print("Eastward edges:", (edge_df["orientation"] == "east").sum())
print("Northward edges:", (edge_df["orientation"] == "north").sum())
print("Duplicate edges:", edge_df.duplicated(
    subset=["cell_1", "cell_2"]
).sum())

edge_df.to_csv("rook_adjacency_edges.csv", index=False)

print("\nSaved: rook_adjacency_edges.csv")
print("\nFirst 10 edges:")
print(edge_df.head(10).to_string(index=False))
