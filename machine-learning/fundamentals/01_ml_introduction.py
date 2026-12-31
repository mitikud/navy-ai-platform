import numpy as np

from sklearn.linear_model import LinearRegression


def main() -> None:

    # Historical transaction counts.
    X = np.array([
        [1],
        [2],
        [3],
        [4],
        [5]
    ])

    # print("x: ", X)

    # Historical total transaction amounts.
    y = np.array([
        100,
        200,
        300,
        400,
        500
    ])

    # Create the learning algorithm.
    model = LinearRegression()

    # print("model : ", model)

    # Learn the relationship between X and y.
    model.fit(X, y)
   
    # Predict the amount for seven transactions.
    prediction = model.predict([[7]])

    print("Learned coefficient:", model.coef_)
    print("Learned intercept:", model.intercept_)
    print("Predicted amount:", prediction[0])


if __name__ == "__main__":
    main()