import numpy as np


def main():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(500, 2))

    y = (
        X @ np.array([2., 3.])
        + 1
        + rng.normal(0, 0.5, 500)
    )

    design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    parameters = np.linalg.lstsq(
        design,
        y,
        rcond=None
    )[0]

    predictions = design @ parameters

    residuals = y - predictions

    durbin_watson = (
        np.sum(np.diff(residuals) ** 2)
        / np.sum(residuals ** 2)
    )

    print("Mean residual:", residuals.mean())

    print("Durbin-Watson:", durbin_watson)

    print("Matrix rank:", np.linalg.matrix_rank(design))

    print("Condition number:", np.linalg.cond(design))

    print(
        "Feature correlation:",
        np.corrcoef(X, rowvar=False)
    )


if __name__ == "__main__":
    main()