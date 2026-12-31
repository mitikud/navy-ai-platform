import numpy as np


def empirical_risk(X, y, weight):

    predictions = X * weight

    return float(
        np.mean((y - predictions) ** 2)
    )


def main() -> None:

    X = np.array([1, 2, 3], dtype=float)

    y = np.array([2, 4, 6], dtype=float)

    candidates = np.linspace(
        -5,
        5,
        1001
    )

    losses = np.array([
        empirical_risk(X, y, weight)
        for weight in candidates
    ])

    best_index = np.argmin(losses)

    best_weight = candidates[best_index]

    print("Optimal weight:", best_weight)

    print("Minimum loss:", losses[best_index])


if __name__ == "__main__":
    main()