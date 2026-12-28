import numpy as np

from navy_ai.synthetic_data_models import (
    SyntheticDataConfig
)

from navy_ai.transaction_generator import (
    SyntheticBankingDataGenerator
)


def main() -> None:

    config = SyntheticDataConfig()

    generator = SyntheticBankingDataGenerator(
        config
    )

    customers, transactions = generator.generate()

    print(
        "Total customer records:",
        customers["customer_id"].size
    )

    print(
        "Total transaction rows:",
        transactions["transaction_id"].size
    )

    # Find first occurrence of every transaction ID
    unique_ids, indices = np.unique(
        transactions["transaction_id"],
        return_index=True
    )

    # Preserve original row order
    indices = np.sort(indices)

    clean_transactions = {
        column: values[indices]
        for column, values
        in transactions.items()
    }

    print("Unique transactions:", unique_ids.size)

    fraud_mask = (
        clean_transactions["is_fraud"] == 1
    )

    normal_mask = ~fraud_mask

    fraud_count = np.count_nonzero(
        fraud_mask
    )

    fraud_rate = fraud_mask.mean()

    print("Fraud count:", fraud_count)

    print(f"Fraud rate: {fraud_rate:.2%}")

    amounts = (
        clean_transactions["amount_cents"] / 100
    )

    if fraud_mask.any():

        print(
            "Average fraud amount:",
            amounts[fraud_mask].mean()
        )

    if normal_mask.any():

        print(
            "Average normal amount:",
            amounts[normal_mask].mean()
        )

    missing_channels = np.count_nonzero(
        clean_transactions["channel"] == ""
    )

    print("Missing channels:", missing_channels)

    categories, counts = np.unique(
        clean_transactions["transaction_type"],
        return_counts=True
    )

    print("\nTransaction category summary:")

    for category, count in zip(
        categories,
        counts
    ):

        print(category, count)

    # Identify large transactions
    high_value_mask = amounts >= 1000

    print(
        "Transactions of at least $1000:",
        high_value_mask.sum()
    )

    # Calculate transaction amount percentiles
    print(
        "Amount percentiles:",
        np.percentile(
            amounts,
            [25, 50, 75, 95, 99]
        )
    )


if __name__ == "__main__":
    main()