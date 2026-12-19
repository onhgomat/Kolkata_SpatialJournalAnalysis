
import pandas as pd

from build_adjacency import (
    build_rook_edges,
    get_valid_cells,
)


def make_cells(coordinates):
    return pd.DataFrame([
        {
            "grid_id": f"R{row:02d}C{col:02d}",
            "row": row,
            "col": col,
        }
        for row, col in coordinates
    ])


def run_test(name, cells, expected_edges):
    edges = build_rook_edges(cells)

    actual = len(edges)
    duplicates = edges.duplicated(
        subset=["cell_1", "cell_2"]
    ).sum()

    passed = actual == expected_edges and duplicates == 0

    print(f"\n{name}")
    print("-" * 55)
    print("Input cells:", len(cells))
    print("Expected edges:", expected_edges)
    print("Actual edges:", actual)
    print("Duplicate edges:", duplicates)
    print("Result:", "PASS" if passed else "FAIL")

    return passed


def main():
    print("=" * 65)
    print("T02: ROOK ADJACENCY TESTS")
    print("=" * 65)

    results = []

    # T02-A: Complete 2x2 grid
    grid_2x2 = make_cells([
        (0, 0), (0, 1),
        (1, 0), (1, 1),
    ])

    results.append(
        run_test("T02-A: Complete 2x2 grid", grid_2x2, 4)
    )

    # T02-B: Diagonal-only cells
    diagonal = make_cells([
        (0, 0),
        (1, 1),
    ])

    results.append(
        run_test("T02-B: Diagonal-only cells", diagonal, 0)
    )

    # T02-C: 3x3 grid with centre cell excluded
    coordinates = [
        (row, col)
        for row in range(3)
        for col in range(3)
        if (row, col) != (1, 1)
    ]

    grid_3x3_missing_centre = make_cells(coordinates)

    results.append(
        run_test(
            "T02-C: 3x3 grid with excluded centre",
            grid_3x3_missing_centre,
            8,
        )
    )

    # T02-D: Actual Kolkata dataset
    source = pd.read_csv("Data_master_500m.csv")
    valid = get_valid_cells(source)
    actual_edges = build_rook_edges(valid)

    actual_count = len(actual_edges)
    east_count = (actual_edges["orientation"] == "east").sum()
    north_count = (actual_edges["orientation"] == "north").sum()

    valid_ids = set(valid["grid_id"])
    endpoint_ids = (
        set(actual_edges["cell_1"])
        | set(actual_edges["cell_2"])
    )

    duplicate_count = actual_edges.duplicated(
        subset=["cell_1", "cell_2"]
    ).sum()

    actual_pass = (
        len(valid) == 34
        and actual_count == 54
        and east_count == 28
        and north_count == 26
        and duplicate_count == 0
        and endpoint_ids == valid_ids
    )

    print("\nT02-D: Actual Kolkata dataset")
    print("-" * 55)
    print("Valid cells:", len(valid))
    print("Expected edges: 54")
    print("Actual edges:", actual_count)
    print("Eastward edges:", east_count)
    print("Northward edges:", north_count)
    print("Duplicate edges:", duplicate_count)
    print("All valid cells represented:", endpoint_ids == valid_ids)
    print("Result:", "PASS" if actual_pass else "FAIL")

    results.append(actual_pass)

    # Final summary
    print("\n" + "=" * 65)
    print("T02 FINAL SUMMARY")
    print("=" * 65)

    for index, passed in enumerate(results, start=1):
        print(
            f"T02-{chr(64 + index)}:",
            "PASS" if passed else "FAIL",
        )

    print(f"\nPassed: {sum(results)}/{len(results)}")
    print("Overall result:", "PASS" if all(results) else "FAIL")


if __name__ == "__main__":
    main()
