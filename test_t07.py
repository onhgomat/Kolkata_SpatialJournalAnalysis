import numpy as np
import pandas as pd

SCENARIO_FILE = "jmis_six_scenario_results.csv"
SUMMARY_FILE = "jmis_scenario_summary.csv"
PERSISTENCE_FILE = "jmis_persistence_all_edges.csv"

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


print("\n========== T07: SENSITIVITY AND PERSISTENCE TEST ==========\n")

try:
    scenarios = pd.read_csv(SCENARIO_FILE)
    summary = pd.read_csv(SUMMARY_FILE)
    persistence = pd.read_csv(PERSISTENCE_FILE)

    edge_key = ["cell_1", "cell_2"]

    # 1. Basic structure
    check("Scenario results contain 324 rows", len(scenarios) == 324)
    check("Scenario summary contains 6 rows", len(summary) == 6)
    check("Persistence file contains 54 rows", len(persistence) == 54)

    required_scenario = [
        "cell_1", "cell_2", "JMIS", "high_interface",
        "scenario", "standardization", "road_weight",
        "building_weight", "Q75",
        "RFD_z_1", "BFD_z_1", "RFD_z_2", "BFD_z_2"
    ]

    required_summary = [
        "scenario", "standardization", "road_weight",
        "building_weight", "Q75", "high_interfaces"
    ]

    required_persistence = [
        "cell_1", "cell_2", "high_scenarios",
        "persistent_high"
    ]

    check(
        "Required scenario columns exist",
        set(required_scenario).issubset(scenarios.columns)
    )
    check(
        "Required summary columns exist",
        set(required_summary).issubset(summary.columns)
    )
    check(
        "Required persistence columns exist",
        set(required_persistence).issubset(persistence.columns)
    )

    if not (
        set(required_scenario).issubset(scenarios.columns)
        and set(required_summary).issubset(summary.columns)
        and set(required_persistence).issubset(persistence.columns)
    ):
        raise ValueError("Required columns are missing.")

    # 2. Scenario count and structure
    scenario_names = sorted(scenarios["scenario"].unique())
    summary_names = sorted(summary["scenario"].unique())

    check("Exactly 6 unique scenarios", len(scenario_names) == 6)
    check("Summary covers the same 6 scenarios",
          scenario_names == summary_names)

    counts = scenarios.groupby("scenario").size()

    check(
        "Each scenario contains 54 interfaces",
        len(counts) == 6 and (counts == 54).all()
    )

    scenarios["high_interface"] = (
        scenarios["high_interface"].astype(str).str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )

    persistence["persistent_high"] = (
        persistence["persistent_high"].astype(str).str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )

    check(
        "High-interface flags are valid",
        scenarios["high_interface"].notna().all()
        and persistence["persistent_high"].notna().all()
    )

    # 3. Unique edges within each scenario
    scenarios["_edge"] = list(zip(
        scenarios["cell_1"], scenarios["cell_2"]
    ))

    unique_edges = scenarios.groupby("scenario")["_edge"].nunique()

    check(
        "No duplicate interfaces within scenarios",
        len(unique_edges) == 6 and (unique_edges == 54).all()
    )

    reference_edges = set(
        scenarios.loc[scenarios["scenario"] == scenario_names[0], "_edge"]
    )

    same_edges = all(
        set(group["_edge"]) == reference_edges
        for _, group in scenarios.groupby("scenario")
    )

    check("Same 54 interfaces used in all scenarios", same_edges)

    # 4. Validate weights
    weight_sum = (
        scenarios["road_weight"] + scenarios["building_weight"]
    )

    check(
        "Road and building weights sum to 1",
        np.allclose(weight_sum, 1.0)
    )

    expected_weights = {
        (1/3, 2/3),
        (0.5, 0.5),
        (2/3, 1/3),
    }

    actual_weights = set(zip(
        scenarios["road_weight"].round(6),
        scenarios["building_weight"].round(6)
    ))

    expected_weights_rounded = {
        (round(a, 6), round(b, 6))
        for a, b in expected_weights
    }

    check(
        "Three intended weight combinations used",
        actual_weights == expected_weights_rounded
    )

    check(
        "Both SD and IQR standardizations represented",
        set(scenarios["standardization"]) == {"SD", "IQR"}
    )

    # 5. Independently recompute JMIS
    dr = scenarios["RFD_z_2"] - scenarios["RFD_z_1"]
    db = scenarios["BFD_z_2"] - scenarios["BFD_z_1"]

    expected_jmis = np.sqrt(
        scenarios["road_weight"] * dr**2
        + scenarios["building_weight"] * db**2
    )

    check(
        "JMIS independently recomputed for all 324 rows",
        np.allclose(
            scenarios["JMIS"], expected_jmis,
            atol=1e-8, rtol=1e-8
        )
    )

    # 6. Recompute Q75 and high-interface flags
    q75_check = True
    high_check = True

    for name, group in scenarios.groupby("scenario"):
        q75 = group["JMIS"].quantile(0.75)

        if not np.allclose(group["Q75"], q75, atol=1e-8):
            q75_check = False

        expected_high = group["JMIS"] >= q75

        if not np.array_equal(
            group["high_interface"].to_numpy(),
            expected_high.to_numpy()
        ):
            high_check = False

    check("Q75 independently matches all 6 scenarios", q75_check)
    check("High-interface flags match recomputed Q75", high_check)

    # 7. Compare scenario summary
    summary_check = True

    for _, row in summary.iterrows():
        group = scenarios[
            scenarios["scenario"] == row["scenario"]
        ]

        actual_q75 = group["JMIS"].quantile(0.75)
        actual_high = int(group["high_interface"].sum())

        if (
            not np.isclose(row["Q75"], actual_q75, atol=1e-8)
            or int(row["high_interfaces"]) != actual_high
        ):
            summary_check = False

    check("Scenario summary matches detailed results", summary_check)

    check(
        "14 high interfaces in every scenario",
        (scenarios.groupby("scenario")["high_interface"].sum() == 14).all()
    )

    # 8. Independently reconstruct persistence
    reconstructed = (
        scenarios.groupby(edge_key)["high_interface"]
        .sum()
        .rename("reconstructed_high_scenarios")
        .reset_index()
    )

    merged = persistence.merge(
        reconstructed,
        on=edge_key,
        how="outer",
        indicator=True
    )

    check(
        "Persistence contains exactly the same 54 edges",
        len(merged) == 54 and (merged["_merge"] == "both").all()
    )

    count_check = np.array_equal(
        merged["high_scenarios"].to_numpy(),
        merged["reconstructed_high_scenarios"].to_numpy()
    )

    check("High-scenario counts independently reconstructed", count_check)

    expected_persistent = (
        merged["reconstructed_high_scenarios"] >= 5
    )

    check(
        "Persistence follows the >=5-of-6 rule",
        np.array_equal(
            merged["persistent_high"].to_numpy(),
            expected_persistent.to_numpy()
        )
    )

    check(
        "Exactly 12 persistent high interfaces",
        int(merged["persistent_high"].sum()) == 12
    )

    check(
        "Exactly 10 interfaces selected in all 6 scenarios",
        int((merged["reconstructed_high_scenarios"] == 6).sum()) == 10
    )

    print("\nScenario summary:")
    print(
        summary[
            ["scenario", "standardization", "road_weight",
             "building_weight", "Q75", "high_interfaces"]
        ].to_string(index=False)
    )

    print("\nPersistence distribution:")
    print(
        merged["reconstructed_high_scenarios"]
        .value_counts().sort_index().to_string()
    )

except Exception as error:
    failed += 1
    print("\nERROR DURING T07:", repr(error))

print("\n========== T07 SUMMARY ==========")
print("Passed:", passed)
print("Failed:", failed)
print("Total:", passed + failed)

if failed == 0:
    print("\nT07 RESULT: PASS")
else:
    print("\nT07 RESULT: FAIL")
