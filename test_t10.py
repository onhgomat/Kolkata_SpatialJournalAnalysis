
import importlib.util
import numpy as np
import pandas as pd


# ============================================================
# T10: MORAN'S I AND MULTIPLE-TESTING VALIDATION
# ============================================================

SEED = 20261217
PERMUTATIONS = 999
TOLERANCE = 1e-5

passed = 0
failed = 0
skipped = 0


def report(name, condition, details=""):
    global passed, failed

    print("\n" + "-" * 65)
    print(name)
    print("-" * 65)

    if details:
        print(details)

    if condition:
        print("Result: PASS")
        passed += 1
    else:
        print("Result: FAIL")
        failed += 1


def build_weights(cells, edges):
    ids = cells["grid_id"].tolist()
    index = {cell: i for i, cell in enumerate(ids)}

    W = np.zeros((len(ids), len(ids)), dtype=float)

    for edge in edges.itertuples():
        if edge.cell_1 not in index or edge.cell_2 not in index:
            raise ValueError("Unknown cell in adjacency edges.")

        i = index[edge.cell_1]
        j = index[edge.cell_2]

        W[i, j] = 1
        W[j, i] = 1

    degree = W.sum(axis=1)

    W = np.divide(
        W,
        degree[:, None],
        out=np.zeros_like(W),
        where=degree[:, None] != 0,
    )

    return W


def calculate_morans_i(values, W):
    x = np.asarray(values, dtype=float)
    n = len(x)

    if not np.isfinite(x).all():
        raise ValueError("Non-finite input values.")

    z = x - x.mean()
    denominator = np.sum(z ** 2)

    if denominator == 0:
        return np.nan

    return (
        (n / W.sum())
        * ((z @ W @ z) / denominator)
    )


def permutation_test(values, W, permutations=999, seed=SEED):
    rng = np.random.default_rng(seed)

    observed = calculate_morans_i(values, W)

    simulated = np.array([
        calculate_morans_i(rng.permutation(values), W)
        for _ in range(permutations)
    ])

    p_value = (
        1 + np.sum(np.abs(simulated) >= abs(observed))
    ) / (permutations + 1)

    return observed, p_value, simulated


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


def main():

    global skipped

    print("=" * 65)
    print("T10: MORAN'S I AND MULTIPLE-TESTING TESTS")
    print("=" * 65)

    # --------------------------------------------------------
    # LOAD REAL DATA
    # --------------------------------------------------------

    cells = pd.read_csv("valid_standardized_cells.csv")
    edges = pd.read_csv("rook_adjacency_edges.csv")
    global_results = pd.read_csv("morans_i_results.csv")
    lisa = pd.read_csv("local_morans_lisa_results.csv")
    conditional = pd.read_csv(
        "local_morans_conditional_results.csv"
    )

    ids = cells["grid_id"].tolist()
    n = len(ids)

    W = build_weights(cells, edges)

    print("\nReal dataset:")
    print("Valid cells:", n)
    print("Rook edges:", len(edges))
    print("Local LISA rows:", len(lisa))
    print("Conditional LISA rows:", len(conditional))

    # --------------------------------------------------------
    # T10-A: REAL-DATA GLOBAL MORAN'S I
    # --------------------------------------------------------

    expected = {
        "RFD": 0.435133,
        "BFD": 0.439710,
    }

    checks = []

    for variable, expected_value in expected.items():

        observed = calculate_morans_i(
            cells[variable].to_numpy(),
            W,
        )

        actual = global_results.loc[
            global_results["variable"] == variable,
            "Morans_I",
        ]

        if len(actual) != 1:
            checks.append(False)
            continue

        checks.append(
            np.isclose(
                observed,
                expected_value,
                atol=TOLERANCE,
            )
            and np.isclose(
                actual.iloc[0],
                observed,
                atol=TOLERANCE,
            )
        )

        print(
            f"{variable}: calculated={observed:.6f}, "
            f"saved={actual.iloc[0]:.6f}, "
            f"reference={expected_value:.6f}"
        )

    report(
        "T10-A: REAL-DATA GLOBAL MORAN'S I",
        all(checks),
    )

    # --------------------------------------------------------
    # T10-B: CHECKERBOARD CONTROL
    # --------------------------------------------------------

    checker = np.array([
        1, -1, 1,
        -1, 1, -1,
        1, -1, 1,
    ], dtype=float)

    checker_W = np.zeros((9, 9), dtype=float)

    for r in range(3):
        for c in range(3):
            i = r * 3 + c

            for nr, nc in [
                (r - 1, c),
                (r + 1, c),
                (r, c - 1),
                (r, c + 1),
            ]:
                if 0 <= nr < 3 and 0 <= nc < 3:
                    checker_W[i, nr * 3 + nc] = 1

    checker_degree = checker_W.sum(axis=1)

    checker_W = np.divide(
        checker_W,
        checker_degree[:, None],
        out=np.zeros_like(checker_W),
        where=checker_degree[:, None] != 0,
    )

    checker_i = calculate_morans_i(checker, checker_W)

    report(
        "T10-B: CHECKERBOARD CONTROL",
        np.isclose(checker_i, -1.0, atol=TOLERANCE),
        f"Checkerboard Moran's I: {checker_i:.6f}",
    )

    # --------------------------------------------------------
    # T10-C: CONSTANT INPUT
    # --------------------------------------------------------

    constant = np.ones(n)

    constant_i = calculate_morans_i(constant, W)

    report(
        "T10-C: CONSTANT INPUT",
        np.isnan(constant_i),
        f"Constant-input Moran's I: {constant_i}",
    )

    # --------------------------------------------------------
    # T10-D: PERMUTATION REPRODUCIBILITY
    # --------------------------------------------------------

    values = cells["RFD"].to_numpy(dtype=float)

    observed_1, p1, simulated_1 = permutation_test(
        values, W, PERMUTATIONS, SEED
    )

    observed_2, p2, simulated_2 = permutation_test(
        values, W, PERMUTATIONS, SEED
    )

    reproducible = (
        np.isclose(observed_1, observed_2)
        and np.isclose(p1, p2)
        and np.array_equal(simulated_1, simulated_2)
    )

    report(
        "T10-D: PERMUTATION REPRODUCIBILITY",
        reproducible,
        f"First p-value: {p1:.6f}\n"
        f"Second p-value: {p2:.6f}",
    )

    # --------------------------------------------------------
    # T10-E: GLOBAL PERMUTATION SIGNIFICANCE
    # --------------------------------------------------------

    global_checks = []

    for variable in ["RFD", "BFD"]:

        row = global_results[
            global_results["variable"] == variable
        ]

        if len(row) != 1:
            global_checks.append(False)
            continue

        p = float(row.iloc[0]["permutation_p"])

        global_checks.append(
            np.isfinite(p) and 0 <= p <= 0.05
        )

        print(f"{variable} permutation p-value: {p:.6f}")

    report(
        "T10-E: GLOBAL PERMUTATION SIGNIFICANCE",
        all(global_checks),
    )

    # --------------------------------------------------------
    # T10-F: LOCAL MORAN'S I OUTPUT VALIDATION
    # --------------------------------------------------------

    local_checks = []

    for variable in ["RFD", "BFD"]:

        subset = lisa[lisa["variable"] == variable]

        if len(subset) != n:
            local_checks.append(False)
            continue

        x = cells.set_index("grid_id").loc[
            subset["grid_id"], variable
        ].to_numpy(dtype=float)

        z = (x - x.mean()) / x.std(ddof=1)

        subset_W = W[
            [ids.index(cell) for cell in subset["grid_id"]],
            :,
        ]

        lag = subset_W @ (
            (cells.set_index("grid_id").loc[ids, variable].to_numpy()
             - cells[variable].mean())
            / cells[variable].std(ddof=1)
        )

        expected_local = z * lag

        local_checks.append(
            np.allclose(
                subset["local_moran_I"].to_numpy(),
                expected_local,
                atol=TOLERANCE,
            )
        )

    report(
        "T10-F: LOCAL MORAN'S I CALCULATIONS",
        all(local_checks),
        "Checked local I = standardized value × spatial lag.",
    )

    # --------------------------------------------------------
    # T10-G: BH MULTIPLE-TESTING CORRECTION
    # --------------------------------------------------------

    known_p = np.array([0.01, 0.04, 0.03, 0.002])

    expected_bh = np.array([
        0.02,
        0.04,
        0.04,
        0.008,
    ])

    actual_bh = bh_adjust(known_p)

    synthetic_ok = np.allclose(
        actual_bh,
        expected_bh,
        atol=TOLERANCE,
    )

    saved_bh_checks = []

    for variable in ["RFD", "BFD"]:

        subset = lisa[lisa["variable"] == variable]

        expected_values = bh_adjust(
            subset["permutation_p"].to_numpy()
        )

        saved_bh_checks.append(
            np.allclose(
                subset["BH_adjusted_p"].to_numpy(),
                expected_values,
                atol=TOLERANCE,
            )
        )

        conditional_subset = conditional[
            conditional["variable"] == variable
        ]

        conditional_expected = bh_adjust(
            conditional_subset["permutation_p"].to_numpy()
        )

        saved_bh_checks.append(
            np.allclose(
                conditional_subset["BH_adjusted_p"].to_numpy(),
                conditional_expected,
                atol=TOLERANCE,
            )
        )

    report(
        "T10-G: BH MULTIPLE-TESTING CORRECTION",
        synthetic_ok and all(saved_bh_checks),
        f"Synthetic expected: {expected_bh}\n"
        f"Synthetic actual:   {actual_bh}",
    )

    # --------------------------------------------------------
    # T10-H: ESDA COMPARISON (OPTIONAL)
    # --------------------------------------------------------

    if (
        importlib.util.find_spec("esda") is not None
        and importlib.util.find_spec("libpysal") is not None
    ):
        try:
            from esda import Moran
            from libpysal.weights import W as PySALWeights

            neighbours = {}

            for i in range(n):
                neighbours[i] = np.where(
                    W[i] > 0
                )[0].tolist()

            weights = PySALWeights(neighbours)
            weights.transform = "R"

            esda_checks = []

            for variable in ["RFD", "BFD"]:

                x = cells[variable].to_numpy(dtype=float)

                reference = Moran(
                    x,
                    weights,
                    transformation="R",
                    permutations=0,
                )

                own = calculate_morans_i(x, W)

                esda_checks.append(
                    np.isclose(
                        own,
                        reference.I,
                        atol=TOLERANCE,
                    )
                )

                print(
                    f"{variable}: own={own:.6f}, "
                    f"esda={reference.I:.6f}"
                )

            report(
                "T10-H: ESDA IMPLEMENTATION COMPARISON",
                all(esda_checks),
            )

        except Exception as exc:
            skipped += 1
            print("\nT10-H: SKIPPED")
            print("Reason:", str(exc))

    else:
        skipped += 1
        print("\nT10-H: SKIPPED")
        print("Reason: esda or libpysal is not installed.")

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("T10 FINAL SUMMARY")
    print("=" * 65)

    print("Passed:", passed)
    print("Failed:", failed)
    print("Skipped:", skipped)

    print(
        "\nOverall result:",
        "PASS" if failed == 0 else "FAIL",
    )


if __name__ == "__main__":
    main()
