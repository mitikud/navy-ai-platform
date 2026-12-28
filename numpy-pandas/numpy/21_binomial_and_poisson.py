import numpy as np


def main() -> None:

    rng = np.random.default_rng(42)

    # Simulate 10,000 transaction labels
    fraud_labels = rng.binomial(
        n=1,
        p=0.02,
        size=10000
    )

    fraud_count = fraud_labels.sum()

    normal_count = (
        fraud_labels.size - fraud_count
    )

    print("Total:", fraud_labels.size)

    print("Normal:", normal_count)

    print("Fraud:", fraud_count)

    print(
        "Observed fraud rate:",
        fraud_labels.mean()
    )

    # Number of fraudulent transactions
    # in each of 30 simulated batches
    fraud_per_batch = rng.binomial(
        n=1000,
        p=0.02,
        size=30
    )

    print("Fraud per batch:")
    print(fraud_per_batch)

    # Daily transaction counts
    daily_transactions = rng.poisson(
        lam=5,
        size=30
    )

    print("Daily transactions:")
    print(daily_transactions)

    print(
        "Average daily transactions:",
        daily_transactions.mean()
    )

    print(
        "Total transactions:",
        daily_transactions.sum()
    )


if __name__ == "__main__":
    main()