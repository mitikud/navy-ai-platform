from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = root / "data" / "raw" / "synthetic"

    output = root / "data" / "processed" / "pandas"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    customers = pd.read_csv(
        source / "customers.csv"
    )

    transactions = pd.read_csv(
        source / "transactions.csv"
    )

    # Remove exact duplicates
    clean = transactions.drop_duplicates().copy()

    if clean["transaction_id"].duplicated().any():

        raise ValueError(
            "Conflicting transaction IDs"
        )

    if clean["customer_id"].isna().any():

        raise ValueError(
            "Missing transaction customer ID"
        )

    if customers["customer_id"].isna().any():

        raise ValueError(
            "Missing customer ID"
        )

    # Join customer information
    enriched = clean.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    if (enriched["_merge"] != "both").any():

        raise ValueError(
            "Orphan transactions detected"
        )

    # Calculate customer spending
    summary = enriched.groupby(
        "customer_id",
        as_index=False
    ).agg(
        transaction_count=("transaction_id", "size"),
        total_amount_cents=("amount_cents", "sum"),
        average_amount_cents=("amount_cents", "mean")
    )

    # Digital channel spending
    digital_mask = enriched["channel"].isin(
        ["MOBILE", "WEB"]
    )

    enriched["digital_amount_cents"] = (
        enriched["amount_cents"].where(
            digital_mask,
            0
        )
    )

    digital = enriched.groupby(
        "customer_id",
        as_index=False
    ).agg(
        digital_spending_cents=(
            "digital_amount_cents",
            "sum"
        )
    )

    summary = summary.merge(
        digital,
        on="customer_id",
        validate="one_to_one"
    )

    # Digital spending ratio
    summary["digital_spending_ratio"] = (
        summary["digital_spending_cents"]
        / summary["total_amount_cents"].replace(
            0,
            np.nan
        )
    )

    # Channel frequency
    channels = enriched["channel"].fillna("UNKNOWN")

    frequency = pd.crosstab(
        enriched["customer_id"],
        channels
    )

    frequency = frequency.add_prefix(
        "count_"
    ).reset_index()

    summary = summary.merge(
        frequency,
        on="customer_id",
        how="left",
        validate="one_to_one"
    )

    # Financial reconciliation
    assert (
        summary["total_amount_cents"].sum()
        == clean["amount_cents"].sum()
    )

    print("Financial reconciliation passed")

    # Top customers
    top = summary.nlargest(
        10,
        "total_amount_cents"
    )

    print("\nTop ten customers:")
    print(top.to_string(index=False))

    # Export report
    summary.to_csv(
        output / "customer_spending_report.csv",
        index=False
    )

    print("\nReport exported successfully")


if __name__ == "__main__":
    main()