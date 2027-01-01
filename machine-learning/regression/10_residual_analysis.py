import numpy as np


def main():

    actual = np.array([100., 200., 300., 400.])

    predicted = np.array([110., 180., 290., 420.])

    residuals = actual - predicted

    print("Residuals:", residuals)

    print("Mean residual:", residuals.mean())

    print("Residual std:", residuals.std())

    print("MAE:", np.mean(np.abs(residuals)))

    print("MSE:", np.mean(residuals ** 2))

    print("RMSE:", np.sqrt(
        np.mean(residuals ** 2)
    ))


if __name__ == "__main__":
    main()