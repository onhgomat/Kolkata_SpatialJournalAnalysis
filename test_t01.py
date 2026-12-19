import pandas as pd

FILE = "Data_master_500m.csv"

df = pd.read_csv(FILE)

def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )

# Common JMIS paired-cell filtering
common_valid = df[
    (~to_bool(df["low_data_road"]))
    & (~to_bool(df["low_data_built"]))
    & df["RFD"].notna()
    & df["BFD"].notna()
].copy()

# Additional filtering used by analyze_kolkata.py
analysis_valid = common_valid[
    common_valid[["RFD_thick", "RFD_thin"]].notna().all(axis=1)
].copy()

# Read generated standardization output
standardized = pd.read_csv("valid_standardized_cells.csv")

# Read adjacency endpoints
edges = pd.read_csv("rook_adjacency_edges.csv")
adjacency_ids = set(edges["cell_1"]) | set(edges["cell_2"])

common_ids = set(common_valid["grid_id"])
analysis_ids = set(analysis_valid["grid_id"])
standardized_ids = set(standardized["grid_id"])

print("\n========== T01 VALID-CELL FILTERING AUDIT ==========")

print("\n1. INPUT DATA")
print("Total cells:", len(df))
print("Duplicate grid IDs:", df["grid_id"].duplicated().sum())

print("\n2. FILTERING COUNTS")
print("Common paired-valid cells:", len(common_ids))
print("analyze_kolkata valid cells:", len(analysis_ids))
print("Standardized output cells:", len(standardized_ids))
print("Adjacency endpoint cells:", len(adjacency_ids))

print("\n3. CROSS-SCRIPT COMPARISON")
print("Standardization matches common rule:",
      standardized_ids == common_ids)
print("Adjacency matches common rule:",
      adjacency_ids == common_ids)
print("analyze_kolkata matches common rule:",
      analysis_ids == common_ids)

print("\n4. CELL ID DIFFERENCES")
print("Missing from standardization:",
      sorted(common_ids - standardized_ids))
print("Missing from adjacency:",
      sorted(common_ids - adjacency_ids))
print("Additional in standardization:",
      sorted(standardized_ids - common_ids))
print("Additional in adjacency:",
      sorted(adjacency_ids - common_ids))
print("Excluded by analyze_kolkata:",
      sorted(common_ids - analysis_ids))

print("\n5. BOOLEAN INTERPRETATION")
test_values = pd.Series(["true", "1", "yes", "false", "0", "no"])
print(pd.DataFrame({
    "input": test_values,
    "interpreted_as_true": to_bool(test_values)
}).to_string(index=False))

print("\n6. MISSING MEASUREMENT CELLS")
print(df.loc[
    df[["RFD", "BFD", "RFD_thick", "RFD_thin"]].isna().any(axis=1),
    ["grid_id", "RFD", "BFD", "RFD_thick", "RFD_thin"]
].to_string(index=False))

print("\n7. FINAL T01 ASSESSMENT")
checks = {
    "Expected 34 paired-valid cells": len(common_ids) == 34,
    "Standardization matches": standardized_ids == common_ids,
    "Adjacency matches": adjacency_ids == common_ids,
    "Boolean values interpreted correctly":
        to_bool(test_values).tolist()
        == [True, True, True, False, False, False],
}

for name, passed in checks.items():
    print(("PASS" if passed else "FAIL") + ":", name)

print("\nNote: analyze_kolkata uses additional hierarchy measurements.")
print("Its filtering rule is reported separately.")
