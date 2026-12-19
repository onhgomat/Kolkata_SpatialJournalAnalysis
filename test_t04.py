
import math

from calculate_jmis import calculate_jmis


TOLERANCE = 1e-10


def check_close(actual, expected):
    return math.isclose(
        float(actual),
        float(expected),
        rel_tol=TOLERANCE,
        abs_tol=TOLERANCE,
    )


def run_test(test_id, description, actual, expected):
    passed = check_close(actual, expected)

    print(f"\n{test_id}: {description}")
    print("-" * 60)
    print(f"Actual JMIS:   {float(actual):.10f}")
    print(f"Expected JMIS: {float(expected):.10f}")
    print("Result:", "PASS" if passed else "FAIL")

    return passed


def main():
    print("=" * 65)
    print("T04: JMIS VALUE AND SIGN-INVARIANCE TESTS")
    print("=" * 65)

    results = []

    # T04-A: Basic calculation with equal weights
    actual = calculate_jmis(3, 4)
    expected = math.sqrt(0.5 * 9 + 0.5 * 16)

    results.append(
        run_test(
            "T04-A",
            "Delta RFD=3, Delta BFD=4, equal weights",
            actual,
            expected,
        )
    )

    # T04-B: Reverse both signs
    actual = calculate_jmis(-3, -4)

    results.append(
        run_test(
            "T04-B",
            "Both differences have reversed signs",
            actual,
            expected,
        )
    )

    # T04-C: Both differences are zero
    actual = calculate_jmis(0, 0)
    expected_zero = 0.0

    results.append(
        run_test(
            "T04-C",
            "Both differences are zero",
            actual,
            expected_zero,
        )
    )

    # T04-D: Unequal weights
    actual = calculate_jmis(
        3,
        4,
        road_weight=1 / 3,
        building_weight=2 / 3,
    )

    expected_weighted = math.sqrt(
        (1 / 3) * 9 + (2 / 3) * 16
    )

    results.append(
        run_test(
            "T04-D",
            "Unequal weights: road=1/3, building=2/3",
            actual,
            expected_weighted,
        )
    )

    # T04-E: Swap cell order
    forward = calculate_jmis(3, 4)
    reverse = calculate_jmis(-3, -4)

    passed = check_close(forward, reverse)

    print("\nT04-E: Swap cell order")
    print("-" * 60)
    print(f"Forward JMIS: {float(forward):.10f}")
    print(f"Reverse JMIS: {float(reverse):.10f}")
    print("Result:", "PASS" if passed else "FAIL")

    results.append(passed)

    # T04-F: Reverse only the road difference
    actual = calculate_jmis(-3, 4)

    results.append(
        run_test(
            "T04-F",
            "Reverse only the road difference",
            actual,
            math.sqrt(12.5),
        )
    )

    # T04-G: Reverse only the building difference
    actual = calculate_jmis(3, -4)

    results.append(
        run_test(
            "T04-G",
            "Reverse only the building difference",
            actual,
            math.sqrt(12.5),
        )
    )

    # T04-H: Invalid weights must be rejected
    print("\nT04-H: Invalid weights")
    print("-" * 60)

    try:
        calculate_jmis(
            3,
            4,
            road_weight=0.8,
            building_weight=0.8,
        )
        print("Expected ValueError, but no error occurred.")
        results.append(False)

    except ValueError as error:
        print("Expected validation error:", error)
        print("Result: PASS")
        results.append(True)

    print("\n" + "=" * 65)
    print("T04 FINAL SUMMARY")
    print("=" * 65)

    for index, passed in enumerate(results, start=1):
        print(
            f"T04-{chr(64 + index)}:",
            "PASS" if passed else "FAIL",
        )

    print(f"\nPassed: {sum(results)}/{len(results)}")
    print("Overall result:", "PASS" if all(results) else "FAIL")


if __name__ == "__main__":
    main()
