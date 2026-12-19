
import sys
import numpy as np
import pandas as pd

FILES = {
    "jmis": "jmis_edge_results.csv",
    "high": "jmis_high_interfaces_q75.csv",
    "persistence": "jmis_persistence_all_edges.csv",
    "scenario_summary": "jmis_scenario_summary.csv",
    "scenarios": "jmis_six_scenario_results.csv",
    "domain_sensitivity": "similarity_domain_threshold_sensitivity.csv",
    "domains": "spatial_similarity_domains.csv",
    "domain_profile": "similarity_domain_profile.csv",
}

EXPECTED = {
    "valid_cells": 34,
    "edges": 54,
    "east_edges": 28,
    "north_edges": 26,
    "jmis_q75": 0.9426105778843015,
    "high_edges": 14,
    "persistent_edges": 12,
    "all_six_persistent": 10,
    "domain_count": 7,
}

results = []


def check(name, condition, detail=""):
    status = bool(condition)
    results.append((name, status, detail))
    print(
        f"{'PASS' if status else 'FAIL'}: {name}"
        + (f" | {detail}" if detail else "")
    )


def to_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def edge_keys(df):
    return {
        tuple(sorted((str(row.cell_1), str(row.cell_2))))
        for row in df.itertuples()
    }


def main():
    print("=" * 70)
    print("T12: GOLDEN REGRESSION TEST ON REAL DATA")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load all required outputs
    # ---------------------------------------------------------
    loaded = {}

    for name, filename in FILES.items():
        try:
            loaded[name] = pd.read_csv(filename)
            print(f"Loaded: {filename} {loaded[name].shape}")
        except Exception as exc:
            check(f"File available: {filename}", False, str(exc))

    if len(loaded) != len(FILES):
        print("\nCannot continue: one or more required files are missing.")
        sys.exit(1)

    jmis = loaded["jmis"]
    high = loaded["high"]
    persistence = loaded["persistence"]
    summary = loaded["scenario_summary"]
    scenarios = loaded["scenarios"]
    sensitivity = loaded["domain_sensitivity"]
    domains = loaded["domains"]
    profile = loaded["domain_profile"]

    # ---------------------------------------------------------
    # 2. Main dataset dimensions
    # ---------------------------------------------------------
    check(
        "T12-A: JMIS interface count",
        len(jmis) == EXPECTED["edges"],
        f"Actual={len(jmis)}, Expected=54",
    )

    check(
        "T12-B: Orientation counts",
        (
            (jmis["orientation"] == "east").sum() == 28
            and (jmis["orientation"] == "north").sum() == 26
        ),
        (
            f"East={(jmis['orientation'] == 'east').sum()}, "
            f"North={(jmis['orientation'] == 'north').sum()}"
        ),
    )

    check(
        "T12-C: Unique JMIS edges",
        len(edge_keys(jmis)) == 54,
        f"Unique edges={len(edge_keys(jmis))}",
    )

    check(
        "T12-D: No missing JMIS values",
        jmis["JMIS"].notna().all()
        and np.isfinite(jmis["JMIS"]).all(),
    )

    # ---------------------------------------------------------
    # 3. Golden JMIS regression
    # ---------------------------------------------------------
    calculated_jmis = np.sqrt(
        0.5 * jmis["delta_RFD_z"].to_numpy() ** 2
        + 0.5 * jmis["delta_BFD_z"].to_numpy() ** 2
    )

    recomputation_ok = np.allclose(
        calculated_jmis,
        jmis["JMIS"].to_numpy(),
        rtol=1e-9,
        atol=1e-9,
    )

    check(
        "T12-E: Independent JMIS recomputation",
        recomputation_ok,
        "Equal-weight formula",
    )

    actual_q75 = jmis["JMIS"].quantile(0.75)

    check(
        "T12-F: Golden JMIS Q75",
        np.isclose(
            actual_q75,
            EXPECTED["jmis_q75"],
            atol=1e-6,
        ),
        f"Actual={actual_q75:.12f}",
    )

    check(
        "T12-G: Golden mean JMIS",
        np.isclose(jmis["JMIS"].mean(), 0.773183, atol=1e-5),
        f"Actual={jmis['JMIS'].mean():.6f}",
    )

    # ---------------------------------------------------------
    # 4. High-interface consistency
    # ---------------------------------------------------------
    high_keys = edge_keys(high)
    expected_high_keys = edge_keys(
        jmis[jmis["JMIS"] >= actual_q75]
    )

    check(
        "T12-H: High-interface count",
        len(high) == EXPECTED["high_edges"],
        f"Actual={len(high)}, Expected=14",
    )

    check(
        "T12-I: High-interface edge consistency",
        high_keys == expected_high_keys,
        f"Matching edges={len(high_keys & expected_high_keys)}",
    )

    check(
        "T12-J: High-interface flags",
        "high_interface" in high.columns
        and to_bool(high["high_interface"]).all(),
    )

    # ---------------------------------------------------------
    # 5. Six-scenario sensitivity regression
    # ---------------------------------------------------------
    scenario_counts = scenarios.groupby("scenario").size()
    scenario_high_counts = (
        scenarios.assign(
            high_flag=to_bool(scenarios["high_interface"])
        )
        .groupby("scenario")["high_flag"]
        .sum()
    )

    check(
        "T12-K: Six sensitivity scenarios",
        scenarios["scenario"].nunique() == 6
        and len(summary) == 6,
        f"Scenarios={scenarios['scenario'].nunique()}",
    )

    check(
        "T12-L: 54 edges per scenario",
        len(scenario_counts) == 6
        and (scenario_counts == 54).all(),
        f"Counts={scenario_counts.to_dict()}",
    )

    check(
        "T12-M: 14 high interfaces per scenario",
        len(scenario_high_counts) == 6
        and (scenario_high_counts == 14).all(),
        f"Counts={scenario_high_counts.to_dict()}",
    )

    check(
        "T12-N: 324 total scenario records",
        len(scenarios) == 324,
        f"Actual={len(scenarios)}, Expected=324",
    )

    # Reconstruct persistence from the six scenario records.
    scenario_flags = scenarios.copy()
    scenario_flags["high_flag"] = to_bool(
        scenario_flags["high_interface"]
    )

    reconstructed = (
        scenario_flags.groupby(["cell_1", "cell_2"])["high_flag"]
        .sum()
        .reset_index(name="reconstructed_high_scenarios")
    )

    reconstructed_map = {
        tuple(sorted((str(row.cell_1), str(row.cell_2)))):
        int(row.reconstructed_high_scenarios)
        for row in reconstructed.itertuples()
    }

    persistence_map = {
        tuple(sorted((str(row.cell_1), str(row.cell_2)))):
        int(row.high_scenarios)
        for row in persistence.itertuples()
    }

    check(
        "T12-O: Persistence reconstructed from scenarios",
        reconstructed_map == persistence_map,
        f"Compared edges={len(reconstructed_map)}",
    )

    persistent_flags = to_bool(persistence["persistent_high"])

    check(
        "T12-P: Persistent high-interface count",
        persistent_flags.sum() == EXPECTED["persistent_edges"],
        f"Actual={persistent_flags.sum()}, Expected=12",
    )

    check(
        "T12-Q: Persistent threshold consistency",
        (
            persistent_flags.to_numpy()
            == (persistence["high_scenarios"].to_numpy() >= 5)
        ).all(),
        "Persistent means high in at least 5 of 6 scenarios",
    )

    all_six = (persistence["high_scenarios"] == 6).sum()

    check(
        "T12-R: Interfaces high in all six scenarios",
        all_six == EXPECTED["all_six_persistent"],
        f"Actual={all_six}, Expected=10",
    )

    # ---------------------------------------------------------
    # 6. Similarity-domain regression
    # ---------------------------------------------------------
    expected_thresholds = {
        "Q50": (27, 10, 13),
        "Q75": (40, 7, 14),
        "Q90": (48, 2, 33),
    }

    threshold_ok = True

    for threshold, expected in expected_thresholds.items():
        row = sensitivity[
            sensitivity["threshold"] == threshold
        ]

        if len(row) != 1:
            threshold_ok = False
            continue

        actual = (
            int(row.iloc[0]["retained_edges"]),
            int(row.iloc[0]["components"]),
            int(row.iloc[0]["largest_domain"]),
        )

        if actual != expected:
            threshold_ok = False

    check(
        "T12-S: Domain threshold golden values",
        threshold_ok,
        "Q50=(27,10,13), Q75=(40,7,14), Q90=(48,2,33)",
    )

    check(
        "T12-T: Number of similarity domains",
        domains["similarity_domain"].nunique()
        == EXPECTED["domain_count"],
        f"Actual={domains['similarity_domain'].nunique()}",
    )

    check(
        "T12-U: All 34 cells assigned to domains",
        len(domains) == EXPECTED["valid_cells"]
        and domains["similarity_domain"].notna().all()
        and domains["grid_id"].nunique() == 34,
        f"Assigned cells={domains['grid_id'].nunique()}",
    )

    domain_counts = (
        domains.groupby("similarity_domain")
        .size()
        .sort_index()
    )

    profile_counts = (
        profile.set_index("similarity_domain")["cell_count"]
        .sort_index()
    )

    check(
        "T12-V: Domain profile consistency",
        domain_counts.equals(profile_counts.astype(int)),
        f"Domain sizes={domain_counts.to_dict()}",
    )

    check(
        "T12-W: Domain sizes sum to 34",
        int(domain_counts.sum()) == 34,
        f"Total={domain_counts.sum()}",
    )

    # ---------------------------------------------------------
    # 7. Final result
    # ---------------------------------------------------------
    passed = sum(status for _, status, _ in results)
    failed = len(results) - passed

    print("\n" + "=" * 70)
    print("T12 FINAL SUMMARY")
    print("=" * 70)
    print(f"Total checks : {len(results)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")

    if failed == 0:
        print("\nOVERALL RESULT: PASS")
    else:
        print("\nOVERALL RESULT: FAIL")
        print("\nFailed checks:")
        for name, status, detail in results:
            if not status:
                print(f"- {name}: {detail}")

    print("=" * 70)

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
