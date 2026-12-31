import numpy as np

from sklearn.utils.class_weight import (
    compute_class_weight
)


def main() -> None:

    y = np.array(
        [0] * 9800 + [1] * 200
    )

    classes, counts = np.unique(
        y,
        return_counts=True
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y
    )

    for label, count, weight in zip(
        classes,
        counts,
        weights
    ):

        print(
            f"Class: {label}, "
            f"Count: {count}, "
            f"Weight: {weight:.4f}"
        )


if __name__ == "__main__":
    main()