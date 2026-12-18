import numpy as np
import pandas as pd

cells = pd.read_csv("valid_standardized_cells.csv")
edges = pd.read_csv("rook_adjacency_edges.csv")

ids = cells["grid_id"].tolist()
n = len(ids)
index = {cell: i for i, cell in enumerate(ids)}

W = np.zeros((n, n), dtype=float)

for r in edges.itertuples():
    if r.cell_1 in index and r.cell_2 in index:
        i, j = index[r.cell_1], index[r.cell_2]
        W[i, j] = 1
        W[j, i] = 1

row_sums = W.sum(axis=1)
W = np.divide(
    W,
    row_sums[:, None],
    out=np.zeros_like(W),
    where=row_sums[:, None] != 0
)

def bh_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]

    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(m)
    result[order] = adjusted
    return result

rng = np.random.default_rng(20261217)
permutations = 999
all_results = []

for variable in ["RFD", "BFD"]:
    x = cells[variable].to_numpy(dtype=float)
    z = (x - x.mean()) / x.std(ddof=1)

    lag = W @ z
    observed = z * lag

    simulated = np.empty((permutations, n))

    for b in range(permutations):
        zp = rng.permutation(z)
        simulated[b] = zp * (W @ zp)

    p_values = (
        1 + np.sum(
            np.abs(simulated) >= np.abs(observed)[None, :],
            axis=0
        )
    ) / (permutations + 1)

    adjusted = bh_adjust(p_values)

    for i in range(n):
        if z[i] >= 0 and lag[i] >= 0:
            quadrant = "High-High"
        elif z[i] < 0 and lag[i] < 0:
            quadrant = "Low-Low"
        elif z[i] >= 0 and lag[i] < 0:
            quadrant = "High-Low"
        else:
            quadrant = "Low-High"

        all_results.append({
            "grid_id": ids[i],
            "variable": variable,
            "standardized_value": z[i],
            "spatial_lag": lag[i],
            "local_moran_I": observed[i],
            "permutation_p": p_values[i],
            "BH_adjusted_p": adjusted[i],
            "quadrant": quadrant,
            "significant_05": adjusted[i] < 0.05
        })

results = pd.DataFrame(all_results)
results.to_csv("local_morans_lisa_results.csv", index=False)

print("Total local observations:", len(results))
print("Permutations per cell:", permutations)

for variable in ["RFD", "BFD"]:
    subset = results[results["variable"] == variable]

    print(f"\n{variable} quadrant counts:")
    print(subset["quadrant"].value_counts().to_string())

    print("\nSignificant cells after BH correction:")
    significant = subset[subset["significant_05"]]
    if significant.empty:
        print("None")
    else:
        print(significant[
            ["grid_id", "local_moran_I", "BH_adjusted_p", "quadrant"]
        ].round(5).to_string(index=False))

print("\nSaved: local_morans_lisa_results.csv")
