import pandas as pd
import numpy as np
from collections import defaultdict, deque

print("\n========== T08: SIMILARITY-DOMAIN THRESHOLD TEST ==========\n")

edges = pd.read_csv("jmis_edge_results.csv")
thresholds = pd.read_csv("similarity_domain_threshold_sensitivity.csv")
domains = pd.read_csv("spatial_similarity_domains.csv")

passed = 0
failed = 0
audit = []

def check(name, condition):
    global passed, failed
    if condition:
        print(f"PASS: {name}")
        passed += 1
    else:
        print(f"FAIL: {name}")
        failed += 1

# --------------------------------------------------
# 1. Basic input validation
# --------------------------------------------------

required_edges = {"cell_1", "cell_2", "JMIS"}
required_thresholds = {
    "threshold", "cutoff", "retained_edges",
    "components", "largest_domain"
}
required_domains = {
    "grid_id", "row", "col",
    "similarity_domain", "domain_size"
}

check("Edge file required columns", required_edges.issubset(edges.columns))
check("Threshold file required columns", required_thresholds.issubset(thresholds.columns))
check("Domain file required columns", required_domains.issubset(domains.columns))

valid_ids = set(domains["grid_id"].astype(str))
check("Exactly 34 valid cells", len(valid_ids) == 34)
check("No duplicate domain cell IDs", domains["grid_id"].is_unique)
check("Exactly 54 input edges", len(edges) == 54)

edge_pairs = [
    tuple(sorted((str(a), str(b))))
    for a, b in zip(edges["cell_1"], edges["cell_2"])
]

check("No duplicate undirected edges", len(edge_pairs) == len(set(edge_pairs)))
check("No self-loop edges", all(a != b for a, b in edge_pairs))
check("All edge endpoints belong to valid cells",
      all(a in valid_ids and b in valid_ids for a, b in edge_pairs))

jmis = pd.to_numeric(edges["JMIS"], errors="coerce")
check("All JMIS values are finite", np.isfinite(jmis).all())
check("All JMIS values are nonnegative", (jmis >= 0).all())

# --------------------------------------------------
# 2. Independent connected-component calculation
# --------------------------------------------------

def calculate_components(cell_ids, edge_data, cutoff):
    graph = {cell: set() for cell in cell_ids}

    for _, row in edge_data.iterrows():
        if float(row["JMIS"]) <= cutoff:
            a = str(row["cell_1"])
            b = str(row["cell_2"])
            graph[a].add(b)
            graph[b].add(a)

    visited = set()
    components = []

    for start in sorted(cell_ids):
        if start in visited:
            continue

        queue = deque([start])
        visited.add(start)
        component = set()

        while queue:
            node = queue.popleft()
            component.add(node)

            for neighbour in graph[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        components.append(component)

    return components

# --------------------------------------------------
# 3. Verify threshold values and graph results
# --------------------------------------------------

expected = {
    "Q50": {"edges": 27, "components": 10, "largest": 13},
    "Q75": {"edges": 40, "components": 7, "largest": 14},
    "Q90": {"edges": 48, "components": 2, "largest": 33},
}

check("Exactly three threshold scenarios",
      set(thresholds["threshold"]) == set(expected)
      and len(thresholds) == 3)

check("No duplicate threshold names",
      thresholds["threshold"].is_unique)

for _, row in thresholds.iterrows():
    name = str(row["threshold"])
    cutoff = float(row["cutoff"])

    print(f"\n--- {name} (cutoff={cutoff:.6f}) ---")

    # Independent empirical quantile
    q = int(name[1:]) / 100
    expected_cutoff = float(jmis.quantile(q))

    check(f"{name}: cutoff matches empirical quantile",
          np.isclose(cutoff, expected_cutoff, atol=1e-6))

    # Retain edges using inclusive threshold
    retained = edges[jmis <= cutoff].copy()
    actual_edge_count = len(retained)

    check(f"{name}: retained-edge count",
          actual_edge_count == expected[name]["edges"]
          and actual_edge_count == int(row["retained_edges"]))

    # Independently reconstruct components
    components = calculate_components(valid_ids, edges, cutoff)
    sizes = sorted([len(c) for c in components], reverse=True)

    check(f"{name}: connected-component count",
          len(components) == expected[name]["components"]
          and len(components) == int(row["components"]))

    check(f"{name}: largest component size",
          sizes[0] == expected[name]["largest"]
          and sizes[0] == int(row["largest_domain"]))

    check(f"{name}: all 34 cells assigned exactly once",
          sum(sizes) == 34
          and len(set().union(*components)) == 34)

    audit.append({
        "threshold": name,
        "cutoff": cutoff,
        "retained_edges": actual_edge_count,
        "components": len(components),
        "largest_domain": sizes[0],
        "component_sizes": ",".join(map(str, sizes))
    })

    print("Component sizes:", sizes)

# --------------------------------------------------
# 4. Verify saved Q75 domain assignments
# --------------------------------------------------

q75 = float(
    thresholds.loc[thresholds["threshold"] == "Q75", "cutoff"].iloc[0]
)

q75_components = calculate_components(valid_ids, edges, q75)

saved_groups = defaultdict(set)
for _, row in domains.iterrows():
    saved_groups[str(row["similarity_domain"])].add(str(row["grid_id"]))

saved_components = list(saved_groups.values())

def canonical_partition(groups):
    return {
        frozenset(group)
        for group in groups
    }

check("Saved Q75 domain count is seven",
      len(saved_groups) == 7)

check("Saved Q75 partition matches independently reconstructed components",
      canonical_partition(saved_groups.values())
      == canonical_partition(q75_components))

# Verify each saved domain's size
size_consistent = True
for _, row in domains.iterrows():
    label = str(row["similarity_domain"])
    actual_size = len(saved_groups[label])

    if int(row["domain_size"]) != actual_size:
        size_consistent = False

check("Every saved domain_size matches actual membership",
      size_consistent)

# Verify expected Q75 component-size distribution
saved_sizes = sorted(
    [len(group) for group in saved_groups.values()],
    reverse=True
)

check("Q75 component-size distribution matches reference",
      saved_sizes == [14, 14, 2, 1, 1, 1, 1])

check("Q75 domain sizes sum to 34",
      sum(saved_sizes) == 34)

check("No missing or extra cell assignments",
      set().union(*saved_groups.values()) == valid_ids)

# --------------------------------------------------
# 5. Save independent audit
# --------------------------------------------------

audit_df = pd.DataFrame(audit)
audit_df.to_csv("t08_similarity_domain_audit.csv", index=False)

print("\nIndependent threshold audit:")
print(audit_df.to_string(index=False))

print("\n========== T08 SUMMARY ==========")
print("Passed:", passed)
print("Failed:", failed)
print("Total: ", passed + failed)

if failed == 0:
    print("\nT08 RESULT: PASS")
else:
    print("\nT08 RESULT: FAIL - REVIEW FAILED CHECKS")
