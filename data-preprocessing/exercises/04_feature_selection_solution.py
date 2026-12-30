from pathlib import Path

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


def load_partition(
    source: Path,
    name: str
):

    X = pd.read_csv(
        source / f"X_{name}.csv",
        index_col="transaction_id"
    )

    labels = pd.read_csv(
        source / f"y_{name}.csv",
        index_col="transaction_id"
    )

    if not X.index.is_unique:
        raise ValueError(
            f"Duplicate transaction IDs in {name}"
        )

    if not X.index.equals(labels.index):
        raise ValueError(
            f"Target alignment mismatch in {name}"
        )

    y = labels["is_fraud"]

    if not y.isin([0, 1]).all():
        raise ValueError(
            f"Invalid labels in {name}"
        )

    return X, y


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = (
        root
        / "data"
        / "processed"
        / "scaling"
    )

    destination = (
        root
        / "data"
        / "processed"
        / "selection"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    partitions = {
        name: load_partition(source, name)
        for name in [
            "train",
            "validation",
            "test"
        ]
    }

    X_train, y_train = partitions["train"]

    train_ids = set(X_train.index)

    validation_ids = set(
        partitions["validation"][0].index
    )

    test_ids = set(
        partitions["test"][0].index
    )

    if (
        train_ids & validation_ids
        or train_ids & test_ids
        or validation_ids & test_ids
    ):
        raise ValueError(
            "Transaction IDs overlap between partitions"
        )

    selector = FeatureSelector(
        SelectionConfig(
            method=SelectionMethod.MUTUAL_INFORMATION,
            k=3,
            random_state=42
        )
    )

    # Fit selection on training data only.
    selected_train = selector.fit_transform(
        X_train,
        y_train
    )

    reducer = DimensionalityReducer(
        ReductionConfig(
            method=ReductionMethod.PCA,
            n_components=2,
            standardize=True
        )
    )

    # Fit PCA on selected training features only.
    reducer.fit(selected_train)

    for name, (X, y) in partitions.items():

        selected = selector.transform(X)

        reduced = reducer.transform(selected)

        assert selected.index.equals(y.index)

        assert reduced.index.equals(y.index)

        selected.to_csv(
            destination / f"X_{name}_selected.csv"
        )

        reduced.to_csv(
            destination / f"X_{name}_pca.csv"
        )

        y.to_csv(
            destination / f"y_{name}.csv"
        )

        print(f"\nPartition: {name}")

        print(f"Original: {X.shape}")

        print(f"Selected: {selected.shape}")

        print(f"PCA: {reduced.shape}")

    selector.report().to_csv(
        destination / "feature_selection_report.csv",
        index=False
    )

    reducer.explained_variance_report().to_csv(
        destination / "explained_variance_report.csv",
        index=False
    )

    reducer.component_report().to_csv(
        destination / "pca_component_weights.csv"
    )

    print("\nSelected features:")
    print(selector.selected_features)

    print("\nRemoved features:")
    print(selector.removed_features)

    print("\nExport completed:")
    print(destination)


if __name__ == "__main__":
    main()