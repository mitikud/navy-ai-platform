import numpy as np
import pandas as pd
import pytest

from navy_ai.feature_selector import FeatureSelector

from navy_ai.selection_models import (
    SelectionConfig,
    SelectionMethod
)


@pytest.fixture
def dataset():

    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "amount": rng.uniform(10, 1000, 200),
        "count": rng.poisson(5, 200),
        "device": rng.binomial(1, 0.3, 200),
        "noise": rng.uniform(0, 1, 200)
    })

    y = (X["amount"] > 500).astype(int)

    return X, y


def create_selector(method, **kwargs):

    return FeatureSelector(
        SelectionConfig(
            method=method,
            **kwargs
        )
    )


def test_variance_removes_constant(dataset):

    X, _ = dataset

    X["constant"] = 1

    selector = create_selector(
        SelectionMethod.VARIANCE
    )

    result = selector.fit_transform(X)

    assert "constant" not in result.columns

    assert result.shape[1] == 4


def test_correlation_removes_duplicate(dataset):

    X, _ = dataset

    X["duplicate"] = X["amount"] * 100

    selector = create_selector(
        SelectionMethod.CORRELATION
    )

    result = selector.fit_transform(X)

    assert "duplicate" not in result.columns


@pytest.mark.parametrize(
    "method",
    [
        SelectionMethod.CHI_SQUARE,
        SelectionMethod.ANOVA,
        SelectionMethod.MUTUAL_INFORMATION,
        SelectionMethod.RFE,
        SelectionMethod.RANDOM_FOREST
    ]
)
def test_supervised_selection(dataset, method):

    X, y = dataset

    selector = create_selector(
        method,
        k=2
    )

    result = selector.fit_transform(X, y)

    assert result.shape == (200, 2)


def test_l1_selection(dataset):

    X, y = dataset

    selector = create_selector(
        SelectionMethod.L1,
        k=2,
        regularization_c=1.0
    )

    result = selector.fit_transform(X, y)

    assert 1 <= result.shape[1] <= 2

    assert "amount" in result.columns


def test_chi_square_rejects_negative(dataset):

    X, y = dataset

    X.loc[0, "amount"] = -100

    selector = create_selector(
        SelectionMethod.CHI_SQUARE,
        k=2
    )

    with pytest.raises(ValueError):
        selector.fit(X, y)


def test_target_required(dataset):

    X, _ = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    )

    with pytest.raises(ValueError):
        selector.fit(X)


def test_invalid_target_length(dataset):

    X, y = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    )

    with pytest.raises(ValueError):
        selector.fit(X, y.to_numpy()[:-1])


def test_target_index_mismatch(dataset):

    X, y = dataset

    y = y.sort_index(ascending=False)

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    )

    with pytest.raises(ValueError):
        selector.fit(X, y)


def test_single_target_class(dataset):

    X, _ = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    )

    with pytest.raises(ValueError):
        selector.fit(X, np.zeros(len(X)))


def test_invalid_target_values(dataset):

    X, _ = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    )

    with pytest.raises(ValueError):
        selector.fit(X, np.full(len(X), 2))


def test_k_exceeds_features(dataset):

    X, y = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=100
    )

    with pytest.raises(ValueError):
        selector.fit(X, y)


def test_missing_values(dataset):

    X, _ = dataset

    X.loc[0, "amount"] = np.nan

    selector = create_selector(
        SelectionMethod.VARIANCE
    )

    with pytest.raises(ValueError):
        selector.fit(X)


def test_infinite_values(dataset):

    X, _ = dataset

    X.loc[0, "amount"] = np.inf

    selector = create_selector(
        SelectionMethod.VARIANCE
    )

    with pytest.raises(ValueError):
        selector.fit(X)


def test_forbidden_target_feature(dataset):

    X, y = dataset

    X["is_fraud"] = y

    selector = create_selector(
        SelectionMethod.VARIANCE
    )

    with pytest.raises(ValueError):
        selector.fit(X)


def test_transform_before_fit(dataset):

    X, _ = dataset

    selector = create_selector(
        SelectionMethod.VARIANCE
    )

    with pytest.raises(RuntimeError):
        selector.transform(X)


def test_schema_mismatch(dataset):

    X, _ = dataset

    selector = create_selector(
        SelectionMethod.VARIANCE
    ).fit(X)

    with pytest.raises(ValueError):
        selector.transform(
            X.drop(columns=["amount"])
        )


def test_feature_order_preserved(dataset):

    X, _ = dataset

    selector = create_selector(
        SelectionMethod.VARIANCE
    ).fit(X)

    reversed_columns = X.columns[::-1]

    result = selector.transform(
        X[reversed_columns]
    )

    assert result.columns.tolist() == (
        selector.selected_features
    )


def test_no_input_mutation(dataset):

    X, y = dataset

    original = X.copy(deep=True)

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    )

    selector.fit_transform(X, y)

    pd.testing.assert_frame_equal(
        X,
        original
    )


def test_index_preserved(dataset):

    X, y = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    )

    result = selector.fit_transform(X, y)

    assert result.index.equals(X.index)


def test_report(dataset):

    X, y = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    ).fit(X, y)

    report = selector.report()

    assert len(report) == X.shape[1]

    assert report["selected"].sum() == 2


def test_no_refitting_on_test_data(dataset):

    X, y = dataset

    selector = create_selector(
        SelectionMethod.ANOVA,
        k=2
    ).fit(X.iloc[:150], y.iloc[:150])

    original = selector.selected_features

    test = X.iloc[150:].copy()

    test["noise"] *= 100000

    selector.transform(test)

    assert selector.selected_features == original


def test_all_constant_features_rejected():

    X = pd.DataFrame({
        "a": [1, 1, 1],
        "b": [2, 2, 2]
    })

    selector = create_selector(
        SelectionMethod.VARIANCE
    )

    with pytest.raises(ValueError):
        selector.fit(X)


def test_failed_refit_invalidates_state(dataset):

    X, _ = dataset

    selector = create_selector(
        SelectionMethod.VARIANCE
    ).fit(X)

    with pytest.raises(ValueError):
        selector.fit(X.iloc[:0])

    with pytest.raises(RuntimeError):
        selector.transform(X)