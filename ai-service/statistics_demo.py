import logging

from navy_ai.anomaly_detection import (
    TransactionAnomalyDetector,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s %(message)s"
)


def main():

    historical_transactions = [
        250,
        275,
        300,
        325,
        350,
        280,
        320,
        290,
        310,
        300
    ]

    detector = TransactionAnomalyDetector(
        threshold=3.0
    )

    summary = detector.fit(
        historical_transactions
    )

    print("\n--- Historical Statistics ---")

    print(f"Count: {summary.count}")

    print(f"Minimum: ${summary.minimum:.2f}")

    print(f"Maximum: ${summary.maximum:.2f}")

    print(f"Mean: ${summary.mean:.2f}")

    print(f"Median: ${summary.median:.2f}")

    print(f"Variance: {summary.variance:.2f}")

    print(
        f"Standard deviation: "
        f"${summary.standard_deviation:.2f}"
    )

    new_transactions = {
        "TX-001": 310,
        "TX-002": 350,
        "TX-003": 600,
        "TX-004": 1200,
        "TX-005": 100
    }

    print("\n--- Transaction Evaluation ---")

    for transaction_id, amount in new_transactions.items():

        result = detector.evaluate(
            transaction_id,
            amount
        )

        score = (
            f"{result.z_score:.4f}"
            if result.z_score is not None
            else "N/A"
        )

        print(
            f"\nTransaction: {result.transaction_id}"
            f"\nAmount: ${result.amount:.2f}"
            f"\nZ-score: {score}"
            f"\nStatus: {result.status.value}"
            f"\nReason: {result.reason}"
        )


if __name__ == "__main__":

    main()