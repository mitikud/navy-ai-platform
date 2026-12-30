import pandas as pd

from navy_ai.outlier_handler import OutlierHandler

from navy_ai.outlier_models import (
    OutlierConfig,
    OutlierMethod
)


def main() -> None:

    train = pd.DataFrame({
        "amount_cents": [
            10000, 12000, 13000,
            14000, 15000, 16000,
            18000, 20000, 22000
        ],

        "count_1h": [
            1, 2, 1, 3, 2, 1, 4, 2, 3
        ]
    })

    test = pd.DataFrame({
        "amount_cents": [
            15000, 500000, 18000
        ],

        "count_1h": [
            2, 3, 50
        ]
    })

    handler = OutlierHandler(
        columns=[
            "amount_cents",
            "count_1h"
        ],

        config=OutlierConfig(
            method=OutlierMethod.IQR
        )
    )

    # Learn from training data only
    handler.fit(train)

    print("Learned boundaries:")

    for column, bounds in handler.bounds.items():

        print(column, bounds.model_dump())

    # Preserve original transaction values
    flagged = handler.flag(test)

    print("\nFlagged transactions:")

    print(flagged.to_string(index=False))

    print("\nOutlier report:")

    print(handler.report(test))

    # Optional analytical clipping
    print("\nClipped feature values:")

    print(handler.clip(test))


if __name__ == "__main__":
    main()