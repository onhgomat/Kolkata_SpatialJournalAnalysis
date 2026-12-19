
import pandas as pd


def to_bool(series):
    """Interpret supported boolean representations consistently."""
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


def get_valid_cells(df):
    """Select cells with valid paired RFD and BFD measurements."""
    required = {
        "grid_id",
        "row",
        "col",
        "low_data_road",
        "low_data_built",
        "RFD",
        "BFD",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df["grid_id"].isna().any():
        raise ValueError("Missing grid_id values detected.")

    if df["grid_id"].duplicated().any():
        raise ValueError("Duplicate grid_id values detected.")

    road_fail = to_bool(df["low_data_road"])
    building_fail = to_bool(df["low_data_built"])

    valid = df[
        (~road_fail)
        & (~building_fail)
        & df["RFD"].notna()
        & df["BFD"].notna()
    ].copy()

    valid["row"] = pd.to_numeric(
        valid["row"], errors="raise"
    ).astype(int)

    valid["col"] = pd.to_numeric(
        valid["col"], errors="raise"
    ).astype(int)

    return valid


def build_rook_edges(cells):
    """Create eastward and northward rook-neighbour edges."""
    required = {"grid_id", "row", "col"}
    missing = required - set(cells.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    lookup = {}

    for cell in cells.itertuples(index=False):
        coordinate = (int(cell.row), int(cell.col))

        if coordinate in lookup:
            raise ValueError(
                f"Duplicate grid coordinate detected: {coordinate}"
            )

        lookup[coordinate] = cell.grid_id

    edges = []

    for (row, col), grid_id in lookup.items():

        east = (row, col + 1)
        if east in lookup:
            edges.append((grid_id, lookup[east], "east"))

        north = (row + 1, col)
        if north in lookup:
            edges.append((grid_id, lookup[north], "north"))

    return pd.DataFrame(
        edges,
        columns=["cell_1", "cell_2", "orientation"],
    )


def main():
    df = pd.read_csv("Data_master_500m.csv")

    valid = get_valid_cells(df)
    edge_df = build_rook_edges(valid)

    print("Valid cells:", len(valid))
    print("Rook adjacency edges:", len(edge_df))
    print(
        "Eastward edges:",
        (edge_df["orientation"] == "east").sum(),
    )
    print(
        "Northward edges:",
        (edge_df["orientation"] == "north").sum(),
    )
    print(
        "Duplicate edges:",
        edge_df.duplicated(
            subset=["cell_1", "cell_2"]
        ).sum(),
    )

    edge_df.to_csv("rook_adjacency_edges.csv", index=False)

    print("\nSaved: rook_adjacency_edges.csv")
    print("\nFirst 10 edges:")
    print(edge_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
