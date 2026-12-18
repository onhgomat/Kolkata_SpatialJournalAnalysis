import numpy as np
import pandas as pd

# Load valid cells and rook adjacency
cells = pd.read_csv("valid_standardized_cells.csv")
edges = pd.read_csv("rook_adjacency_edges.csv")

ids = cells["grid_id"].tolist()
n = len(ids)
index = {cell: i for i, cell in enumerate(ids)}

# Binary rook adjacency matrix
W = np.zeros((n, n), dtype=float)

for r in edges.itertuples():
    if r.cell_1 in index and r.cell_2 in index:
        i, j = index[r.cell_1], index[r.cell_2]
        W[i, j] = 1
        W[j, i] = 1

# Row standardisation
row_sums = W.sum(axis=1)
W = np.divide(
    W,
    row_sums[:, None],
    out=np.zeros_like(W),
    where=row_sums[:, None] != 0
)

def morans_i(values):
    x = np.asarray(values, dtype=float)
    z = x - x.mean()

    denominator = np.sum(z ** 2)
    if denominator == 0:
        return np.nan

    numerator = z @ W @ z
    return (n / W.sum()) * (numerator / denominator)

def permutation_test(values, permutations=999, seed=20261217):
    rng = np.random.default_rng(seed)
    observed = morans_i(values)

    simulated = np.array([
        morans_i(rng.permutation(values))
        for _ in range(permutations)
    ])

    p_value = (
        1 + np.sum(np.abs(simulated) >= abs(observed))
    ) / (permutations + 1)

    return observed, p_value, simulated.mean()

results = []

for variable in ["RFD", "BFD"]:
    observed, p_value, null_mean = permutation_test(
        cells[variable].values
    )

    results.append({
        "variable": variable,
        "Morans_I": observed,
        "permutation_p": p_value,
        "null_mean": null_mean,
        "permutations": 999
    })

results_df = pd.DataFrame(results)
results_df.to_csv("morans_i_results.csv", index=False)

print("Valid cells:", n)
print("Rook adjacency links:", int(np.sum(W > 0) / 2))
print("\nGlobal Moran's I:")
print(results_df.round(6).to_string(index=False))
print("\nSaved: morans_i_results.csv")
