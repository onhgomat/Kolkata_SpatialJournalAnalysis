import pandas as pd

df = pd.read_csv("Data_master_500m.csv")

def to_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

valid = df[
    (~to_bool(df["low_data_road"]))
    & (~to_bool(df["low_data_built"]))
    & df["RFD"].notna()
    & df["BFD"].notna()
].copy()

# Sample-standard-deviation standardization (ddof=1)
valid["RFD_z"] = (
    valid["RFD"] - valid["RFD"].mean()
) / valid["RFD"].std(ddof=1)

valid["BFD_z"] = (
    valid["BFD"] - valid["BFD"].mean()
) / valid["BFD"].std(ddof=1)

valid.to_csv("valid_standardized_cells.csv", index=False)

print("Valid cells:", len(valid))
print("RFD mean:", valid["RFD"].mean())
print("RFD sample SD:", valid["RFD"].std(ddof=1))
print("BFD mean:", valid["BFD"].mean())
print("BFD sample SD:", valid["BFD"].std(ddof=1))
print("\nStandardized values:")
print(valid[["grid_id", "RFD_z", "BFD_z"]].head(10).to_string(index=False))
