import numpy as np
import pandas as pd

from navy_ai.ml_models import (
    MLTask,
    BaselineStrategy,
    BaselineConfig
)

from navy_ai.baseline_engine import BaselineEngine


def classification_demo():

    X_train = pd.DataFrame({
        "amount": np.arange(1000),
        "count_1h": np.ones(1000)
    })

    y_train = pd.Series(
        [0] * 980 + [1] * 20,
        index=X_train.index
    )

    X_test = pd.DataFrame({
        "amount": np.arange(1000, 2000),
        "count_1h": np.ones(1000)
    })

    y_test = pd.Series(
        [0] * 980 + [1] * 20,
        index=X_test.index
    )

    engine = BaselineEngine(
        BaselineConfig(
            task=MLTask.CLASSIFICATION,
            strategy=BaselineStrategy.PRIOR
        )
    )

    engine.fit(X_train, y_train)

    report = engine.evaluate(
        X_test,
        y_test
    )

    print("\nClassification report:")

    print(report.model_dump_json(indent=2))

    print("\nModel metadata:")

    print(engine.metadata())

    print("\nClass probabilities:")

    print(
        engine.predict_proba(
            X_test.head()
        )
    )


def regression_demo():

    X_train = pd.DataFrame({
        "count": [1, 2, 3, 4, 5]
    })

    y_train = pd.Series([
        100, 200, 300, 400, 500
    ])

    X_test = pd.DataFrame({
        "count": [6, 7, 8]
    })

    y_test = pd.Series([
        600, 700, 800
    ])

    engine = BaselineEngine(
        BaselineConfig(
            task=MLTask.REGRESSION,
            strategy=BaselineStrategy.MEAN
        )
    )

    engine.fit(X_train, y_train)

    report = engine.evaluate(
        X_test,
        y_test
    )

    print("\nRegression report:")

    print(report.model_dump_json(indent=2))


def main() -> None:

    classification_demo()

    regression_demo()


if __name__ == "__main__":
    main()