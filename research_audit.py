import pandas as pd
from pathlib import Path

files = [
    "valid_standardized_cells.csv",
    "rook_adjacency_edges.csv",
    "jmis_edge_results.csv",
    "lii_cell_results.csv",
    "jmis_high_interfaces_q75.csv",
    "jmis_persistent_high_interfaces.csv",
    "spatial_similarity_domains.csv",
    "similarity_domain_profile.csv",
    "morans_i_results.csv",
    "local_morans_lisa_results.csv"
]

print("JMIS RESEARCH ANALYSIS AUDIT")
print("=" * 55)

for filename in files:
    path = Path(filename)
    if path.exists():
        df = pd.read_csv(path)
        print(f"{filename:<45} {len(df):>5} rows")
    else:
        print(f"{filename:<45} MISSING")

print("\nCore consistency checks")
cells = pd.read_csv("valid_standardized_cells.csv")
edges = pd.read_csv("rook_adjacency_edges.csv")
domains = pd.read_csv("spatial_similarity_domains.csv")
lisa = pd.read_csv("local_morans_lisa_results.csv")

print("Valid cells:", len(cells))
print("Rook edges:", len(edges))
print("Expected degree sum:", 2 * len(edges))
print("Actual degree sum:", pd.concat([
    edges["cell_1"], edges["cell_2"]
]).value_counts().sum())

print("Similarity domains:", domains["similarity_domain"].nunique())
print("Domain cell assignments:", domains["grid_id"].nunique())
print("LISA observations:", len(lisa))

print("\nAudit completed.")
