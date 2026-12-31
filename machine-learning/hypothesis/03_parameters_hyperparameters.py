import numpy as np

from sklearn.tree import DecisionTreeClassifier


def main() -> None:

    X = np.array([
        [100, 0],
        [200, 0],
        [300, 0],
        [500, 1],
        [800, 1],
        [1000, 1]
    ])

    y = np.array([
        0, 0, 0, 1, 1, 1
    ])

    model = DecisionTreeClassifier(
        max_depth=2,
        min_samples_split=2,
        random_state=42
    )

    print("Hyperparameters:")

    print(model.get_params())

    model.fit(X, y)

    print("\nLearned tree depth:")

    print(model.get_depth())

    print("\nLearned feature importance:")

    print(model.feature_importances_)

    print("\nLearned split thresholds:")

    print(model.tree_.threshold)


if __name__ == "__main__":
    main()