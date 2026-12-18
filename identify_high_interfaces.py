import pandas as pd

edges = pd.read_csv("jmis_edge_results.csv")

# Calculate empirical 75th percentile
q75 = edges["JMIS"].quantile(0.75)

# Classify interfaces
edges["high_interface"] = edges["JMIS"] >= q75

# Save high-interface boundaries
high = edges[edges["high_interface"]].copy()
high = high.sort_values("JMIS", ascending=False)

edges.to_csv("jmis_all_interfaces_q75.csv", index=False)
high.to_csv("jmis_high_interfaces_q75.csv", index=False)

print("Total interfaces:", len(edges))
print("Q75 threshold:", round(q75, 6))
print("High-interface count:", len(high))
print("Other-interface count:", len(edges) - len(high))

print("\nHighest-interface boundaries:")
print(
    high[
        [
            "cell_1",
            "cell_2",
            "orientation",
            "JMIS",
            "road_contribution",
            "interface_type"
        ]
    ].round(5).to_string(index=False)
)

print("\nSaved:")
print("jmis_all_interfaces_q75.csv")
print("jmis_high_interfaces_q75.csv")
