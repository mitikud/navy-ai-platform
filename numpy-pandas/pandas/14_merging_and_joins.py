import pandas as pd


def main() -> None:

    customers = pd.DataFrame({
        "customer_id": [101, 102, 103, 104],
        "age": [25, 40, 35, 50],
        "annual_income": [
            45000,
            90000,
            75000,
            120000
        ]
    })

    transactions = pd.DataFrame({
        "transaction_id": [1, 2, 3, 4],
        "customer_id": [101, 101, 102, 105],
        "amount_cents": [
            10000,
            20000,
            50000,
            90000
        ]
    })

    # Demonstrate all join types
    for join_type in [
        "inner",
        "left",
        "right",
        "outer"
    ]:

        result = customers.merge(
            transactions,
            on="customer_id",
            how=join_type,
            validate="one_to_many",
            indicator=True
        )

        print(f"\n--- {join_type.upper()} JOIN ---")
        print(result)

    # Enrich transactions
    enriched = transactions.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    print("\nEnriched transactions:")
    print(enriched)

    # Detect orphan transactions
    orphans = enriched[
        enriched["_merge"] == "left_only"
    ]

    print("\nOrphan transactions:")
    print(orphans)

    # Simulate duplicate customer identifiers
    invalid_customers = pd.concat(
        [customers, customers.iloc[[0]]],
        ignore_index=True
    )

    try:

        transactions.merge(
            invalid_customers,
            on="customer_id",
            validate="many_to_one"
        )

    except pd.errors.MergeError as error:

        print("\nCardinality validation failed:")
        print(error)


if __name__ == "__main__":
    main()