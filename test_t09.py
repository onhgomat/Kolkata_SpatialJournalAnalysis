
import numpy as np


# ============================================================
# T09: PERMUTATION COHERENCE TESTS
# ============================================================

ROWS = 3
COLS = 3
N = ROWS * COLS
PERMUTATIONS = 999
SEED = 20261217
TOLERANCE = 1e-10


def build_rook_weights(rows, cols):
    """Build row-standardized rook adjacency weights."""

    n = rows * cols
    W = np.zeros((n, n), dtype=float)

    for r in range(rows):
        for c in range(cols):
            i = r * cols + c

            neighbours = [
                (r - 1, c),
                (r + 1, c),
                (r, c - 1),
                (r, c + 1),
            ]

            for nr, nc in neighbours:
                if 0 <= nr < rows and 0 <= nc < cols:
                    j = nr * cols + nc
                    W[i, j] = 1.0

    row_sums = W.sum(axis=1)

    W = np.divide(
        W,
        row_sums[:, None],
        out=np.zeros_like(W),
        where=row_sums[:, None] != 0,
    )

    return W


W = build_rook_weights(ROWS, COLS)


def morans_i(values):
    """Calculate global Moran's I."""

    x = np.asarray(values, dtype=float)

    if len(x) != N:
        raise ValueError("Input must contain exactly 9 values.")

    if not np.isfinite(x).all():
        raise ValueError("Input contains non-finite values.")

    z = x - x.mean()
    denominator = np.sum(z ** 2)

    if denominator == 0:
        return np.nan

    numerator = z @ W @ z

    return (N / W.sum()) * (numerator / denominator)


def permutation_test(values, seed=SEED):
    """Calculate Moran's I and permutation p-values."""

    rng = np.random.default_rng(seed)

    observed = morans_i(values)

    simulated = np.array([
        morans_i(rng.permutation(values))
        for _ in range(PERMUTATIONS)
    ])

    # Upper-tail: evidence of positive spatial autocorrelation
    p_upper = (
        1 + np.sum(simulated >= observed - TOLERANCE)
    ) / (PERMUTATIONS + 1)

    # Lower-tail: evidence of negative spatial autocorrelation
    p_lower = (
        1 + np.sum(simulated <= observed + TOLERANCE)
    ) / (PERMUTATIONS + 1)

    # Two-sided permutation p-value
    p_two_sided = (
        1 + np.sum(
            np.abs(simulated) >= abs(observed) - TOLERANCE
        )
    ) / (PERMUTATIONS + 1)

    return {
        "observed": observed,
        "p_upper": p_upper,
        "p_lower": p_lower,
        "p_two_sided": p_two_sided,
        "null_mean": simulated.mean(),
    }


def report_test(name, result, condition):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(f"Observed Moran's I : {result['observed']:.6f}")
    print(f"Upper-tail p-value : {result['p_upper']:.6f}")
    print(f"Lower-tail p-value : {result['p_lower']:.6f}")
    print(f"Two-sided p-value  : {result['p_two_sided']:.6f}")
    print(f"Permutation mean   : {result['null_mean']:.6f}")

    print("Result:", "PASS" if condition else "FAIL")

    return condition


def main():

    print("=" * 65)
    print("T09: PERMUTATION COHERENCE TESTS")
    print("=" * 65)

    print("\nARTIFICIAL GRID")
    print("Grid dimensions:", ROWS, "x", COLS)
    print("Number of cells:", N)
    print("Rook adjacency links:", int(np.sum(W > 0) / 2))
    print("Isolated cells:", int(np.sum(W.sum(axis=1) == 0)))
    print("Permutations:", PERMUTATIONS)
    print("Random seed:", SEED)

    # --------------------------------------------------------
    # T09-A: SMOOTH GRADIENT
    # --------------------------------------------------------

    gradient = np.arange(1, 10, dtype=float)

    print("\nSmooth gradient:")
    print(gradient.reshape(ROWS, COLS))

    gradient_result = permutation_test(gradient)

    t09_a = report_test(
        "T09-A: SMOOTH GRADIENT",
        gradient_result,
        (
            gradient_result["observed"] > 0
            and gradient_result["p_upper"] <= 0.001
        ),
    )

    # --------------------------------------------------------
    # T09-B: CHECKERBOARD
    # --------------------------------------------------------

    checkerboard = np.array([
        1, -1, 1,
        -1, 1, -1,
        1, -1, 1,
    ], dtype=float)

    print("\nCheckerboard:")
    print(checkerboard.reshape(ROWS, COLS))

    checker_result = permutation_test(checkerboard)

    t09_b = report_test(
        "T09-B: CHECKERBOARD",
        checker_result,
        (
            checker_result["observed"] < 0
            and checker_result["p_upper"] >= 0.99
        ),
    )

    # --------------------------------------------------------
    # T09-C: SHUFFLED PATTERN
    # --------------------------------------------------------

    shuffled = np.random.default_rng(0).permutation(
        np.arange(1, 10, dtype=float)
    )

    print("\nShuffled pattern:")
    print(shuffled.reshape(ROWS, COLS))

    shuffled_result = permutation_test(shuffled)

    t09_c = report_test(
        "T09-C: SHUFFLED PATTERN",
        shuffled_result,
        shuffled_result["p_two_sided"] > 0.05,
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    results = {
        "T09-A Smooth gradient": t09_a,
        "T09-B Checkerboard": t09_b,
        "T09-C Shuffled pattern": t09_c,
    }

    print("\n" + "=" * 65)
    print("T09 FINAL SUMMARY")
    print("=" * 65)

    for name, passed in results.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    passed_count = sum(results.values())

    print(f"\nPassed: {passed_count}/3")
    print(
        "Overall result:",
        "PASS" if passed_count == 3 else "FAIL",
    )


if __name__ == "__main__":
    main()
