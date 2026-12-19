
import pandas as pd


def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


def get_valid_cells(df):
    """Apply the paired RFD-BFD validity rule."""
    required = {
        "grid_id",
        "low_data_road",
        "low_data_built",
        "RFD",
        "BFD",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    valid = df[
        (~to_bool(df["low_data_road"]))
        & (~to_bool(df["low_data_built"]))
        & df["RFD"].notna()
        & df["BFD"].notna()
    ].copy()

    return valid


def standardize_cells(valid):
    """Standardize RFD and BFD using sample standard deviation."""
    if valid.empty:
        raise ValueError("No valid paired observations available.")

    result = valid.copy()

    for column in ["RFD", "BFD"]:
        if column not in result.columns:
            raise ValueError(f"Missing required column: {column}")

        result[column] = pd.to_numeric(
            result[column], errors="raise"
        )

        if not result[column].map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        ).all():
            raise ValueError(
                f"{column} contains missing or infinite values."
            )

        if len(result) < 2:
            raise ValueError(
                f"At least two observations are required for {column}."
            )

        mean = result[column].mean()
        sample_sd = result[column].std(ddof=1)

        if not pd.notna(sample_sd) or sample_sd == 0:
            raise ValueError(
                f"Zero variance detected in {column}; "
                "standardization is not possible."
            )

        result[f"{column}_z"] = (
            result[column] - mean
        ) / sample_sd

        if not result[f"{column}_z"].map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        ).all():
            raise ValueError(
                f"Invalid standardized values generated for {column}."
            )

    return result


def main():
    df = pd.read_csv("Data_master_500m.csv")

    valid = get_valid_cells(df)
    standardized = standardize_cells(valid)

    standardized.to_csv(
        "valid_standardized_cells.csv",
        index=False,
    )

    print("Data validation and standardization successful.")
    print("Total input cells:", len(df))
    print("Valid paired cells:", len(standardized))
    print("Excluded cells:", len(df) - len(standardized))

    print("RFD mean:", standardized["RFD"].mean())
    print("RFD sample SD:", standardized["RFD"].std(ddof=1))
    print("BFD mean:", standardized["BFD"].mean())
    print("BFD sample SD:", standardized["BFD"].std(ddof=1))

    print("Output: valid_standardized_cells.csv")


if __name__ == "__main__":
    main()
