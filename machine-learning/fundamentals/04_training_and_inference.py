import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


def main() -> None:

    X_train = np.array([
        [1], [2], [3], [4], [5]
    ])

    y_train = np.array([
        110, 190, 310, 390, 510
    ])

    X_test = np.array([
        [6], [7], [8]
    ])

    y_test = np.array([
        610, 690, 810
    ])

    model = LinearRegression()

    # Training phase.
    model.fit(X_train, y_train)

    # Evaluation phase.
    predictions = model.predict(X_test)

    error = mean_absolute_error(
        y_test,
        predictions
    )

    print("Coefficient:", model.coef_)

    print("Predictions:", predictions)

    print("Actual values:", y_test)

    print("Mean absolute error:", error)

    # Production-style inference.
    new_prediction = model.predict([[10]])

    print("New prediction:", new_prediction)


if __name__ == "__main__":
    main()