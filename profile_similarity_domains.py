import pandas as pd

df = pd.read_csv("spatial_similarity_domains.csv")

# Summarise each spatial domain
summary = (
    df.groupby("similarity_domain")
    .agg(
        cell_count=("grid_id", "count"),
        mean_RFD=("RFD", "mean"),
        sd_RFD=("RFD", "std"),
        min_RFD=("RFD", "min"),
        max_RFD=("RFD", "max"),
        mean_BFD=("BFD", "mean"),
        sd_BFD=("BFD", "std"),
        min_BFD=("BFD", "min"),
        max_BFD=("BFD", "max")
    )
    .reset_index()
    .sort_values("cell_count", ascending=False)
)

# List the cells belonging to each domain
membership = (
    df.groupby("similarity_domain")["grid_id"]
    .apply(lambda x: ", ".join(sorted(x)))
    .reset_index(name="grid_cells")
)

summary = summary.merge(membership, on="similarity_domain")

summary.to_csv("similarity_domain_profile.csv", index=False)

print("Total domains:", len(summary))
print("Total cells:", summary["cell_count"].sum())

print("\nDomain profile:")
print(summary.round(4).to_string(index=False))

print("\nSaved: similarity_domain_profile.csv")
