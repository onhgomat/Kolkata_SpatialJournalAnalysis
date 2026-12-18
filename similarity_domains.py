import pandas as pd
import networkx as nx

edges = pd.read_csv("jmis_edge_results.csv")
cells = pd.read_csv("valid_standardized_cells.csv")

threshold = edges["JMIS"].quantile(0.75)

# Build graph using only relatively low-dissimilarity edges
G = nx.Graph()
G.add_nodes_from(cells["grid_id"])

similar_edges = edges[edges["JMIS"] <= threshold]

for r in similar_edges.itertuples():
    G.add_edge(
        r.cell_1,
        r.cell_2,
        JMIS=r.JMIS,
        orientation=r.orientation
    )

# Identify connected components
components = list(nx.connected_components(G))
components.sort(key=len, reverse=True)

# Assign domain identifiers
assignments = []

for i, component in enumerate(components, start=1):
    for cell_id in sorted(component):
        assignments.append({
            "grid_id": cell_id,
            "similarity_domain": f"D{i:02d}",
            "domain_size": len(component)
        })

domain_df = pd.DataFrame(assignments)

domain_df = cells[
    ["grid_id", "row", "col", "RFD", "BFD"]
].merge(domain_df, on="grid_id")

# Alternative threshold sensitivity
alternative_thresholds = {
    "Q50": edges["JMIS"].quantile(0.50),
    "Q75": edges["JMIS"].quantile(0.75),
    "Q90": edges["JMIS"].quantile(0.90)
}

sensitivity = []

for name, cutoff in alternative_thresholds.items():
    graph = nx.Graph()
    graph.add_nodes_from(cells["grid_id"])

    selected = edges[edges["JMIS"] <= cutoff]

    graph.add_edges_from(
        selected[["cell_1", "cell_2"]].itertuples(
            index=False, name=None
        )
    )

    groups = list(nx.connected_components(graph))

    sensitivity.append({
        "threshold": name,
        "cutoff": cutoff,
        "retained_edges": len(selected),
        "components": len(groups),
        "largest_domain": max(map(len, groups))
    })

sensitivity_df = pd.DataFrame(sensitivity)

domain_df.to_csv("spatial_similarity_domains.csv", index=False)
sensitivity_df.to_csv(
    "similarity_domain_threshold_sensitivity.csv",
    index=False
)

print("Primary Q75 threshold:", round(threshold, 6))
print("Retained similarity edges:", len(similar_edges))
print("Number of domains:", len(components))

print("\nDomain sizes:")
for i, component in enumerate(components, start=1):
    print(f"D{i:02d}: {len(component)} cells")

print("\nThreshold sensitivity:")
print(sensitivity_df.round(5).to_string(index=False))

print("\nSaved:")
print("spatial_similarity_domains.csv")
print("similarity_domain_threshold_sensitivity.csv")
