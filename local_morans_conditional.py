import numpy as np
import pandas as pd

cells = pd.read_csv("valid_standardized_cells.csv")
edges = pd.read_csv("rook_adjacency_edges.csv")

ids = cells["grid_id"].tolist()
n = len(ids)
index = {cell: i for i, cell in enumerate(ids)}

W = np.zeros((n, n), dtype=float)

for r in edges.itertuples():
    i, j = index[r.cell_1], index[r.cell_2]
    W[i, j] = 1
    W[j, i] = 1

degree = W.sum(axis=1)

W = np.divide(
    W,
    degree[:, None],
    out=np.zeros_like(W),
    where=degree[:, None] != 0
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

rng = np.random.default_rng(20261218)
permutations = 999
output = []

for variable in ["RFD", "BFD"]:
    x = cells[variable].to_numpy(dtype=float)
    z = (x - x.mean()) / x.std(ddof=1)

    for i in range(n):
        neighbours = np.where(W[i] > 0)[0]

        if len(neighbours) == 0:
            continue

        observed = z[i] * np.sum(W[i] * z)

        # Conditional randomisation:
        # Keep focal value fixed; permute the remaining values.
        remaining = np.delete(z, i)
        simulated = np.empty(permutations)

        for b in range(permutations):
            permuted = rng.permutation(remaining)
            zp = np.empty(n)
            zp[i] = z[i]
            zp[np.arange(n) != i] = permuted

            simulated[b] = z[i] * np.sum(W[i] * zp)

        p_value = (
            1 + np.sum(np.abs(simulated) >= abs(observed))
        ) / (permutations + 1)

        output.append({
            "grid_id": ids[i],
            "variable": variable,
            "local_moran_I": observed,
            "permutation_p": p_value
        })

results = pd.DataFrame(output)

for variable in ["RFD", "BFD"]:
    mask = results["variable"] == variable
    results.loc[mask, "BH_adjusted_p"] = bh_adjust(
        results.loc[mask, "permutation_p"].values
    )

results["significant_05"] = results["BH_adjusted_p"] < 0.05

results.to_csv(
    "local_morans_conditional_results.csv",
    index=False
)

print("Conditional LISA observations:", len(results))
print("Permutations per cell:", permutations)

for variable in ["RFD", "BFD"]:
    subset = results[results["variable"] == variable]
    significant = subset[subset["significant_05"]]

    print(f"\n{variable}")
    print("Significant cells after BH correction:", len(significant))

    if len(significant):
        print(
            significant[
                ["grid_id", "local_moran_I",
                 "permutation_p", "BH_adjusted_p"]
            ].round(5).to_string(index=False)
        )
    else:
        print("None")

print("\nSaved: local_morans_conditional_results.csv")
