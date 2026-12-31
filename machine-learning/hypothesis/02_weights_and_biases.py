import numpy as np


def main() -> None:

    features = np.array([
        0.8,
        1.0,
        1.0,
        0.6
    ])

    weights = np.array([
        0.5,
        1.2,
        0.8,
        1.5
    ])

    bias = -2.0

    contributions = features * weights

    score = np.dot(features, weights) + bias

    print("Features:", features)

    print("Weights:", weights)

    print("Contributions:", contributions)

    print("Bias:", bias)

    print("Final score:", score)


if __name__ == "__main__":
    main()