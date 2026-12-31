import numpy as np

from sklearn.tree import DecisionTreeClassifier


def rule_based_prediction(amount):

    return int(amount > 1000)


def main() -> None:

    # Features:
    # amount, new_device, foreign, count_1h
    X = np.array([
        [100, 0, 0, 1],
        [2000, 0, 0, 1],
        [5000, 0, 0, 2],
        [300, 0, 0, 3],
        [150, 1, 1, 25],
        [250, 1, 1, 20],
        [500, 1, 1, 30],
        [3000, 1, 1, 15]
    ])

    # Synthetic fraud labels.
    y = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    )

    model.fit(X, y)

    transactions = np.array([
        [2000, 0, 0, 1],
        [150, 1, 1, 25]
    ])

    for transaction in transactions:

        rule_result = rule_based_prediction(
            transaction[0]
        )

        ml_result = model.predict(
            [transaction]
        )[0]

        print("Transaction:", transaction)

        print("Rule prediction:", rule_result)

        print("ML prediction:", ml_result)

        print("-" * 40)


if __name__ == "__main__":
    main()