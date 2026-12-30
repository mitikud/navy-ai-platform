import numpy as np
import pandas as pd

from navy_ai.feature_selector import FeatureSelector

from navy_ai.dimensionality_reducer import (
    DimensionalityReducer
)

from navy_ai.selection_models import (
    SelectionConfig,
    SelectionMethod,
    ReductionConfig,
    ReductionMethod
)


def main() -> None:

    rng = np.random.default_rng(42)

    size = 2000

    X = pd.DataFrame({
        "amount_cents": rng.lognormal(
            9, 1.5, size
        ),
        "count_1h": rng.poisson(3, size),
        "count_24h": rng.poisson(15, size),
        "new_device": rng.binomial(1, 0.1, size),
        "foreign_transaction": rng.binomial(
            1, 0.05, size
        ),
        "random_noise": rng.normal(0, 1, size),
        "constant_feature": np.ones(size)
    })

    X["amount_dollars"] = (
        X["amount_cents"] / 100
    )

    # Artificial target for educational purposes.
    y = pd.Series(
        (
            (X["amount_cents"] > 50000)
            | (
                (X["count_1h"] > 5)
                & (X["new_device"] == 1)
            )
        ).astype(int),
        index=X.index
    )

    # Treat the final 20% as unseen observations.
    cutoff = int(size * 0.8)

    X_train = X.iloc[:cutoff].copy()
    X_test = X.iloc[cutoff:].copy()

    y_train = y.iloc[:cutoff].copy()

    print("Original training shape:")
    print(X_train.shape)

    # Stage 1: Remove constant features.
    variance_selector = FeatureSelector(
        SelectionConfig(
            method=SelectionMethod.VARIANCE
        )
    )

    X_train = variance_selector.fit_transform(
        X_train
    )

    X_test = variance_selector.transform(
        X_test
    )

    print("\nRemoved constant features:")
    print(variance_selector.removed_features)

    # Stage 2: Remove redundant features.
    correlation_selector = FeatureSelector(
        SelectionConfig(
            method=SelectionMethod.CORRELATION,
            correlation_threshold=0.95
        )
    )

    X_train = correlation_selector.fit_transform(
        X_train
    )

    X_test = correlation_selector.transform(
        X_test
    )

    print("\nRemoved correlated features:")
    print(correlation_selector.removed_features)

    # Stage 3: Supervised feature selection.
    selector = FeatureSelector(
        SelectionConfig(
            method=SelectionMethod.RANDOM_FOREST,
            k=4
        )
    )

    X_train = selector.fit_transform(
        X_train,
        y_train
    )

    X_test = selector.transform(X_test)

    print("\nSelected features:")
    print(selector.selected_features)

    print("\nSelection report:")
    print(selector.report())

    print("\nSelected training shape:")
    print(X_train.shape)

    print("\nSelected testing shape:")
    print(X_test.shape)

    # Stage 4: Optional dimensionality reduction.
    reducer = DimensionalityReducer(
        ReductionConfig(
            method=ReductionMethod.PCA,
            n_components=2,
            standardize=True
        )
    )

    Z_train = reducer.fit_transform(
        X_train
    )

    Z_test = reducer.transform(X_test)

    print("\nReduced training shape:")
    print(Z_train.shape)

    print("\nReduced testing shape:")
    print(Z_test.shape)

    print("\nExplained variance:")
    print(reducer.explained_variance_report())

    print("\nComponent weights:")
    print(reducer.component_report())


if __name__ == "__main__":
    main()