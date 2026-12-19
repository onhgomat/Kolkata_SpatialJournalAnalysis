
import pandas as pd

from standardize_cells import standardize_cells


def make_data(rfd, bfd):
    return pd.DataFrame({
        "grid_id": [f"CELL_{i}" for i in range(len(rfd))],
        "RFD": rfd,
        "BFD": bfd,
    })


def expect_error(test_id, description, data, expected_column):
    print(f"\n{test_id}: {description}")
    print("-" * 60)

    try:
        standardize_cells(data)
        print("Expected error: YES")
        print("Actual error: NONE")
        print("Result: FAIL")
        return False

    except ValueError as error:
        message = str(error)
        passed = (
            "Zero variance detected" in message
            and expected_column in message
        )

        print("Actual error:", message)
        print("Result:", "PASS" if passed else "FAIL")
        return passed


def expect_success(test_id, description, data):
    print(f"\n{test_id}: {description}")
    print("-" * 60)

    try:
        result = standardize_cells(data)

        valid = (
            result["RFD_z"].notna().all()
            and result["BFD_z"].notna().all()
            and result["RFD_z"].map(
                lambda x: abs(x) != float("inf")
            ).all()
            and result["BFD_z"].map(
                lambda x: abs(x) != float("inf")
            ).all()
        )

        print("Output rows:", len(result))
        print("RFD z-score mean:", result["RFD_z"].mean())
        print("BFD z-score mean:", result["BFD_z"].mean())
        print("All z-scores finite:", valid)

        if test_id == "T03-E":
            print(
                "RFD sample SD:",
                result["RFD"].std(ddof=1),
            )

        print("Result:", "PASS" if valid else "FAIL")
        return valid

    except Exception as error:
        print("Unexpected error:", repr(error))
        print("Result: FAIL")
        return False


def main():
    print("=" * 65)
    print("T03: ZERO-VARIANCE TESTS")
    print("=" * 65)

    results = []

    # T03-A: Constant RFD
    results.append(expect_error(
        "T03-A",
        "Constant RFD, varying BFD",
        make_data(
            [1.5, 1.5, 1.5, 1.5],
            [1.2, 1.4, 1.6, 1.8],
        ),
        "RFD",
    ))

    # T03-B: Constant BFD
    results.append(expect_error(
        "T03-B",
        "Varying RFD, constant BFD",
        make_data(
            [1.2, 1.4, 1.6, 1.8],
            [1.5, 1.5, 1.5, 1.5],
        ),
        "BFD",
    ))

    # T03-C: Both variables constant
    results.append(expect_error(
        "T03-C",
        "Both RFD and BFD constant",
        make_data(
            [1.5, 1.5, 1.5, 1.5],
            [1.7, 1.7, 1.7, 1.7],
        ),
        "RFD",
    ))

    # T03-D: Both variables varying
    results.append(expect_success(
        "T03-D",
        "Both variables varying",
        make_data(
            [1.1, 1.3, 1.5, 1.7],
            [1.2, 1.4, 1.6, 1.8],
        ),
    ))

    # T03-E: Very small but nonzero variation
    results.append(expect_success(
        "T03-E",
        "Near-zero but nonzero variance",
        make_data(
            [1.0, 1.0 + 1e-10, 1.0 + 2e-10, 1.0 + 3e-10],
            [2.0, 2.1, 2.2, 2.3],
        ),
    ))

    print("\n" + "=" * 65)
    print("T03 FINAL SUMMARY")
    print("=" * 65)

    for index, passed in enumerate(results, start=1):
        print(
            f"T03-{chr(64 + index)}:",
            "PASS" if passed else "FAIL",
        )

    print(f"\nPassed: {sum(results)}/{len(results)}")
    print("Overall result:", "PASS" if all(results) else "FAIL")


if __name__ == "__main__":
    main()
