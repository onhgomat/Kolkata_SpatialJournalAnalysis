import numpy as np
import pandas as pd

from calculate_jmis import calculate_jmis, calculate_road_contribution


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


print("\n========== T05: LAYER ATTRIBUTION TEST ==========\n")

# A. Road-dominant contribution
value = calculate_road_contribution(2, 1)
check("Road-dominant contribution", np.isclose(value, 0.8))

# B. Building-dominant contribution
value = calculate_road_contribution(1, 2)
check("Building-dominant contribution", np.isclose(value, 0.2))

# C. Balanced contribution
value = calculate_road_contribution(1, 1)
check("Balanced contribution", np.isclose(value, 0.5))

# D. Exact road-dominant boundary
value = calculate_road_contribution(np.sqrt(2), 1)
check("Road classification boundary (2/3)", np.isclose(value, 2/3))

# E. Exact building-dominant boundary
value = calculate_road_contribution(1, np.sqrt(2))
check("Building classification boundary (1/3)", np.isclose(value, 1/3))

# F. Both layers have zero contrast
value = calculate_road_contribution(0, 0)
check("Zero-contrast convention", np.isclose(value, 0.5))

# G. Sign invariance
positive = calculate_road_contribution(3, 4)
negative = calculate_road_contribution(-3, -4)
check("Sign invariance", np.isclose(positive, negative))

# H. JMIS and attribution consistency
jmis = calculate_jmis(3, 4)
contribution = calculate_road_contribution(3, 4)
check(
    "JMIS and attribution consistency",
    np.isclose(jmis, np.sqrt(12.5))
    and np.isclose(contribution, 0.36)
)

# I. Vectorized calculation
road = np.array([2, 1, 1, 0], dtype=float)
building = np.array([1, 2, 1, 0], dtype=float)
result = calculate_road_contribution(road, building)
expected = np.array([0.8, 0.2, 0.5, 0.5])
check("Vectorized attribution", np.allclose(result, expected))

# J. Real-data attribution consistency
try:
    df = pd.read_csv("jmis_edge_results.csv")

    required = [
        "delta_RFD_z",
        "delta_BFD_z",
        "road_contribution",
        "interface_type",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        check("Real-data columns available", False, str(missing))
    else:
        expected_contribution = calculate_road_contribution(
            df["delta_RFD_z"].to_numpy(),
            df["delta_BFD_z"].to_numpy(),
        )

        check(
            "Real-data contribution recomputation",
            np.allclose(
                df["road_contribution"].to_numpy(),
                expected_contribution,
                atol=1e-9,
            ),
        )

        expected_class = np.select(
            [
                expected_contribution >= 2/3,
                expected_contribution <= 1/3,
            ],
            [
                "Road-dominant",
                "Building-dominant",
            ],
            default="Balanced",
        )

        check(
            "Real-data classification consistency",
            np.array_equal(
                df["interface_type"].astype(str).to_numpy(),
                expected_class,
            ),
        )

        print("\nReal-data classification counts:")
        print(df["interface_type"].value_counts().to_string())

except FileNotFoundError:
    check("Real-data file available", False, "jmis_edge_results.csv not found")

print("\n========== T05 SUMMARY ==========")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")

if failed == 0:
    print("\nT05 RESULT: PASS")
else:
    print("\nT05 RESULT: FAIL")
