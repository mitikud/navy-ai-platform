import pandas as pd


def main() -> None:

    branch_a = pd.DataFrame({
        "transaction_id": [1, 2],
        "amount_cents": [10000, 20000]
    })

    branch_b = pd.DataFrame({
        "transaction_id": [3, 4],
        "amount_cents": [30000, 40000]
    })

    # Preserve the source of each record
    branch_a["branch"] = "VIRGINIA"
    branch_b["branch"] = "MARYLAND"

    combined = pd.concat(
        [branch_a, branch_b],
        ignore_index=True
    )

    print("Combined transactions:")
    print(combined)

    # Horizontal concatenation
    customer_features = pd.DataFrame(
        {
            "age": [25, 40],
            "annual_income": [45000, 90000]
        },
        index=[101, 102]
    )

    risk_features = pd.DataFrame(
        {
            "risk_score": [0.85, 0.20]
        },
        index=[102, 101]
    )

    features = pd.concat(
        [customer_features, risk_features],
        axis=1
    )

    print("\nAligned customer features:")
    print(features)

    # Demonstrate different schemas
    additional = pd.DataFrame({
        "transaction_id": [5],
        "amount_cents": [50000],
        "channel": ["MOBILE"]
    })

    print("\nOuter concatenation:")

    print(
        pd.concat(
            [branch_a, additional],
            ignore_index=True,
            join="outer"
        )
    )

    print("\nInner concatenation:")

    print(
        pd.concat(
            [branch_a, additional],
            ignore_index=True,
            join="inner"
        )
    )


if __name__ == "__main__":
    main()