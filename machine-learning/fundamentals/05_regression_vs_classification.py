import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier


def main() -> None:

    X = np.array([
        [1], [2], [3], [4], [5], [6]
    ])

    # Regression target.
    amounts = np.array([
        100, 200, 300, 400, 500, 600
    ])

    # Classification target.
    fraud_labels = np.array([
        0, 0, 0, 1, 1, 1
    ])

    regression = LinearRegression()

    regression.fit(X, amounts)

    classification = DecisionTreeClassifier(
        random_state=42
    )

    classification.fit(X, fraud_labels)

    observation = [[4.5]]

    print(
        "Regression:",
        regression.predict(observation)
    )

    print(
        "Classification:",
        classification.predict(observation)
    )

    print(
        "Class probabilities:",
        classification.predict_proba(observation)
    )


if __name__ == "__main__":
    main()