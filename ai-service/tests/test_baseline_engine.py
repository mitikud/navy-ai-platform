import numpy as np
import pandas as pd
import pytest

from navy_ai.ml_models import (
    MLTask,
    BaselineStrategy,
    BaselineConfig
)

from navy_ai.baseline_engine import BaselineEngine


@pytest.fixture
def classification_data():

    X = pd.DataFrame({
        "amount": np.arange(100),
        "count": np.ones(100)
    })

    y = pd.Series(
        [0] * 98 + [1] * 2,
        index=X.index
    )

    return X, y


@pytest.fixture
def regression_data():

    X = pd.DataFrame({
        "count": [1, 2, 3, 4, 5]
    })

    y = pd.Series([
        100, 200, 300, 400, 500
    ])

    return X, y


def classifier():

    return BaselineEngine(
        BaselineConfig(
            task=MLTask.CLASSIFICATION,
            strategy=BaselineStrategy.PRIOR
        )
    )


def regressor():

    return BaselineEngine(
        BaselineConfig(
            task=MLTask.REGRESSION,
            strategy=BaselineStrategy.MEAN
        )
    )


def test_classification_fit(classification_data):

    X, y = classification_data

    engine = classifier().fit(X, y)

    assert engine.metadata()["training_rows"] == 100


def test_majority_prediction(classification_data):

    X, y = classification_data

    predictions = classifier().fit(X, y).predict(X)

    assert (predictions == 0).all()


def test_classification_accuracy(classification_data):

    X, y = classification_data

    report = classifier().fit(X, y).evaluate(X, y)

    assert report.accuracy == pytest.approx(0.98)


def test_fraud_recall(classification_data):

    X, y = classification_data

    report = classifier().fit(X, y).evaluate(X, y)

    assert report.recall == 0


def test_confusion_matrix(classification_data):

    X, y = classification_data

    report = classifier().fit(X, y).evaluate(X, y)

    assert report.true_negative == 98

    assert report.false_negative == 2

    assert report.true_positive == 0

    assert report.false_positive == 0


def test_average_precision(classification_data):

    X, y = classification_data

    report = classifier().fit(X, y).evaluate(X, y)

    assert report.average_precision == pytest.approx(
        0.02
    )


def test_class_probabilities(classification_data):

    X, y = classification_data

    probabilities = (
        classifier().fit(X, y).predict_proba(X)
    )

    assert probabilities.shape == (100, 2)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )

    assert np.allclose(
        probabilities["class_1"],
        0.02
    )


def test_mean_regression(regression_data):

    X, y = regression_data

    predictions = regressor().fit(X, y).predict(X)

    assert np.allclose(predictions, 300)


def test_regression_mae(regression_data):

    X, y = regression_data

    report = regressor().fit(X, y).evaluate(X, y)

    assert report.mae == pytest.approx(120)


def test_regression_mse(regression_data):

    X, y = regression_data

    report = regressor().fit(X, y).evaluate(X, y)

    assert report.mse == pytest.approx(20000)


def test_regression_r2(regression_data):

    X, y = regression_data

    report = regressor().fit(X, y).evaluate(X, y)

    assert report.r2 == pytest.approx(0)


def test_predict_before_fit(classification_data):

    X, _ = classification_data

    with pytest.raises(RuntimeError):

        classifier().predict(X)


def test_invalid_strategy():

    with pytest.raises(ValueError):

        BaselineConfig(
            task=MLTask.CLASSIFICATION,
            strategy=BaselineStrategy.MEAN
        )


def test_invalid_binary_labels(classification_data):

    X, y = classification_data

    y.iloc[0] = 5

    with pytest.raises(ValueError):

        classifier().fit(X, y)


def test_single_training_class(classification_data):

    X, y = classification_data

    y[:] = 0

    with pytest.raises(ValueError):

        classifier().fit(X, y)


def test_missing_features(classification_data):

    X, y = classification_data

    engine = classifier().fit(X, y)

    with pytest.raises(ValueError):

        engine.predict(
            X.drop(columns=["amount"])
        )


def test_missing_values(classification_data):

    X, y = classification_data

    X = X.astype(float)

    X.loc[0, "amount"] = np.nan

    with pytest.raises(ValueError):

        classifier().fit(X, y)


def test_infinite_values(classification_data):

    X, y = classification_data

    X = X.astype(float)

    X.loc[0, "amount"] = np.inf

    with pytest.raises(ValueError):

        classifier().fit(X, y)


def test_target_leakage(classification_data):

    X, y = classification_data

    X["is_fraud"] = y

    with pytest.raises(ValueError):

        classifier().fit(X, y)


def test_target_alignment(classification_data):

    X, y = classification_data

    with pytest.raises(ValueError):

        classifier().fit(
            X,
            y.sort_index(ascending=False)
        )


def test_preserve_prediction_index(
    classification_data
):

    X, y = classification_data

    engine = classifier().fit(X, y)

    test = X.head().copy()

    test.index = range(1000, 1005)

    result = engine.predict(test)

    assert result.index.equals(test.index)


def test_failed_refit(classification_data):

    X, y = classification_data

    engine = classifier().fit(X, y)

    with pytest.raises(ValueError):

        engine.fit(X, y.iloc[:10])

    with pytest.raises(RuntimeError):

        engine.predict(X)


def test_regression_probability_rejected(
    regression_data
):

    X, y = regression_data

    engine = regressor().fit(X, y)

    with pytest.raises(RuntimeError):

        engine.predict_proba(X)


def test_single_class_evaluation(
    classification_data
):

    X, y = classification_data

    engine = classifier().fit(X, y)

    report = engine.evaluate(
        X.iloc[:10],
        y.iloc[:10]
    )

    assert report.average_precision is None

    assert report.balanced_accuracy is None


def test_reordered_features(classification_data):

    X, y = classification_data

    engine = classifier().fit(X, y)

    first = engine.predict(X)

    second = engine.predict(
        X[X.columns[::-1]]
    )

    pd.testing.assert_series_equal(
        first,
        second
    )