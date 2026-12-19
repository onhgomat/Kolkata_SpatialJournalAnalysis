import numpy as np
import pandas as pd


def calculate_degree_and_lii(valid_ids, edges):
    """Independently calculate rook degree and mean incident JMIS."""
    ids = [str(x) for x in valid_ids]
    degree = {cell: 0 for cell in ids}
    total = {cell: 0.0 for cell in ids}

    for _, edge in edges.iterrows():
        a = str(edge["cell_1"])
        b = str(edge["cell_2"])
        value = float(edge["JMIS"])

        if a not in degree or b not in degree:
            raise ValueError(f"Unknown edge endpoint: {a}, {b}")
        if a == b:
            raise ValueError("Self-loop detected")
        if not np.isfinite(value) or value < 0:
            raise ValueError("Invalid JMIS value")

        degree[a] += 1
        degree[b] += 1
        total[a] += value
        total[b] += value

    result = pd.DataFrame({
        "grid_id": ids,
        "degree": [degree[x] for x in ids],
        "LII": [
            total[x] / degree[x] if degree[x] > 0 else np.nan
            for x in ids
        ],
    })

    return result


passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"PASS: {name}")
    else:
        failed += 1
        print(f"FAIL: {name} {detail}")


print("\n========== T06: DEGREE AND LII TEST ==========\n")

# Synthetic graph: A-B, B-C, C-D.
# E is isolated.
synthetic_ids = ["A", "B", "C", "D", "E"]
synthetic_edges = pd.DataFrame({
    "cell_1": ["A", "B", "C"],
    "cell_2": ["B", "C", "D"],
    "JMIS": [2.0, 4.0, 6.0],
})

synthetic = calculate_degree_and_lii(
    synthetic_ids, synthetic_edges
).set_index("grid_id")

check(
    "Synthetic degree calculation",
    synthetic["degree"].to_dict()
    == {"A": 1, "B": 2, "C": 2, "D": 1, "E": 0},
)

check(
    "Synthetic LII calculation",
    np.allclose(
        synthetic.loc[["A", "B", "C", "D"], "LII"],
        [2.0, 3.0, 5.0, 6.0],
    ),
)

check(
    "Isolated cell has degree zero",
    synthetic.loc["E", "degree"] == 0,
)

check(
    "Isolated cell LII is undefined, not zero",
    pd.isna(synthetic.loc["E", "LII"]),
)

check(
    "Degree sum equals twice edge count",
    synthetic["degree"].sum() == 2 * len(synthetic_edges),
)

# Real dataset
try:
    cells = pd.read_csv("valid_standardized_cells.csv")
    edges = pd.read_csv("jmis_edge_results.csv")

    required_cells = ["grid_id"]
    required_edges = ["cell_1", "cell_2", "JMIS"]

    check(
        "Real-data required columns",
        all(c in cells.columns for c in required_cells)
        and all(c in edges.columns for c in required_edges),
    )

    if (
        all(c in cells.columns for c in required_cells)
        and all(c in edges.columns for c in required_edges)
    ):
        cells["grid_id"] = cells["grid_id"].astype(str)
        edges["cell_1"] = edges["cell_1"].astype(str)
        edges["cell_2"] = edges["cell_2"].astype(str)

        result = calculate_degree_and_lii(
            cells["grid_id"].tolist(), edges
        )

        check("Real valid cell count is 34", len(result) == 34)
        check("Real rook edge count is 54", len(edges) == 54)

        check(
            "No duplicate valid cell IDs",
            cells["grid_id"].is_unique,
        )

        normalized_edges = [
            tuple(sorted((a, b)))
            for a, b in zip(edges["cell_1"], edges["cell_2"])
        ]

        check(
            "No duplicate undirected edges",
            len(normalized_edges) == len(set(normalized_edges)),
        )

        check(
            "All edge endpoints belong to valid cells",
            set(edges["cell_1"]).union(set(edges["cell_2"]))
            .issubset(set(cells["grid_id"])),
        )

        check(
            "Degree sum equals 108",
            result["degree"].sum() == 108,
        )

        check(
            "No isolated real-data cells",
            (result["degree"] == 0).sum() == 0,
        )

        check(
            "All real-data LII values are finite",
            np.isfinite(result["LII"]).all(),
        )

        # Independently verify every cell's LII from incident edges.
        manual = {}
        for cell in cells["grid_id"]:
            incident = edges.loc[
                (edges["cell_1"] == cell)
                | (edges["cell_2"] == cell),
                "JMIS",
            ]
            manual[cell] = incident.mean() if len(incident) else np.nan

        calculated = result.set_index("grid_id")["LII"]

        check(
            "Real-data LII matches independent edge means",
            all(
                np.isclose(calculated[cell], manual[cell])
                for cell in manual
            ),
        )

        result.to_csv("t06_degree_lii_audit.csv", index=False)

        print("\nReal-data degree summary:")
        print(result["degree"].describe().to_string())

        print("\nReal-data LII summary:")
        print(result["LII"].describe().to_string())

        print("\nIsolated cells:", (result["degree"] == 0).sum())
        print("Degree sum:", result["degree"].sum())
        print("Audit saved: t06_degree_lii_audit.csv")

except FileNotFoundError as error:
    check("Real-data input files available", False, str(error))

print("\n========== T06 SUMMARY ==========")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")

if failed == 0:
    print("\nT06 RESULT: PASS")
else:
    print("\nT06 RESULT: FAIL")
