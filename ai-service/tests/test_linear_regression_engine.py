import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from navy_ai.linear_regression_engine import (
    LinearRegressionEngine
)

from navy_ai.regression_models import (
    RegressionConfig,
    RegressionMethod
)


@pytest.fixture
def regression_data():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(300, 3))

    y = X @ np.array([2., -3., 0.5]) + 4

    return X, y


@pytest.mark.parametrize(
    "method",
    [
        RegressionMethod.OLS,
        RegressionMethod.PSEUDOINVERSE,
        RegressionMethod.GRADIENT_DESCENT
    ]
)
def test_unregularized_regression(
    method,
    regression_data
):

    X, y = regression_data

    model = LinearRegressionEngine(
        RegressionConfig(
            method=method,
            max_iterations=5000
        )
    ).fit(X, y)

    np.testing.assert_allclose(
        model.coefficients,
        [2, -3, 0.5],
        atol=1e-5
    )

    assert model.intercept == pytest.approx(
        4,
        abs=1e-5
    )


def test_ols_reference(regression_data):

    X, y = regression_data

    custom = LinearRegressionEngine(
        RegressionConfig(
            standardize=False
        )
    ).fit(X, y)

    reference = LinearRegression().fit(
        X, y
    )

    np.testing.assert_allclose(
        custom.predict(X),
        reference.predict(X),
        atol=1e-8
    )


@pytest.mark.parametrize(
    "method",
    [
        RegressionMethod.RIDGE,
        RegressionMethod.LASSO,
        RegressionMethod.ELASTIC_NET
    ]
)
def test_regularization_reference(
    method,
    regression_data
):

    X, y = regression_data

    alpha = 0.1

    custom = LinearRegressionEngine(
        RegressionConfig(
            method=method,
            alpha=alpha,
            l1_ratio=0.5,
            standardize=False,
            max_iterations=10000,
            tolerance=1e-9
        )
    ).fit(X, y)

    if method == RegressionMethod.RIDGE:

        reference = Ridge(
            alpha=len(X) * alpha
        )

    elif method == RegressionMethod.LASSO:

        reference = Lasso(
            alpha=alpha,
            max_iter=10000,
            tol=1e-10
        )

    else:

        reference = ElasticNet(
            alpha=alpha,
            l1_ratio=0.5,
            max_iter=10000,
            tol=1e-10
        )

    reference.fit(X, y)

    np.testing.assert_allclose(
        custom.coefficients,
        reference.coef_,
        atol=1e-5
    )

    assert custom.intercept == pytest.approx(
        reference.intercept_,
        abs=1e-5
    )


def test_polynomial_regression():

    X = np.linspace(
        -3, 3, 100
    ).reshape(-1, 1)

    y = (
        2
        + 3 * X[:, 0]
        + 4 * X[:, 0] ** 2
    )

    model = LinearRegressionEngine(
        RegressionConfig(
            polynomial_degree=2
        )
    ).fit(X, y)

    np.testing.assert_allclose(
        model.coefficients,
        [3, 4],
        atol=1e-8
    )

    assert model.intercept == pytest.approx(2)


def test_rank_deficient_data():

    X = np.array([
        [1., 2.],
        [2., 4.],
        [3., 6.],
        [4., 8.]
    ])

    y = np.array([3., 5., 7., 9.])

    model = LinearRegressionEngine().fit(
        X, y
    )

    np.testing.assert_allclose(
        model.predict(X),
        y,
        atol=1e-8
    )

    assert model.training_result.matrix_rank == 1


def test_constant_feature():

    X = np.ones((10, 1))

    y = np.arange(10, dtype=float)

    model = LinearRegressionEngine().fit(
        X, y
    )

    np.testing.assert_allclose(
        model.predict(X),
        np.full(10, y.mean())
    )


def test_prediction_before_fit():

    model = LinearRegressionEngine()

    with pytest.raises(RuntimeError):

        model.predict([[1, 2]])


def test_invalid_prediction_dimensions(
    regression_data
):

    X, y = regression_data

    model = LinearRegressionEngine().fit(
        X, y
    )

    with pytest.raises(ValueError):

        model.predict([[1, 2]])


def test_dataframe_feature_reordering():

    X = pd.DataFrame({
        "amount": [1., 2., 3., 4.],
        "count": [2., 1., 4., 3.]
    })

    y = 2 * X["amount"] + X["count"]

    model = LinearRegressionEngine().fit(
        X, y
    )

    np.testing.assert_allclose(
        model.predict(X),
        model.predict(X[["count", "amount"]])
    )


def test_dataframe_schema_mismatch():

    X = pd.DataFrame({
        "amount": [1., 2., 3.]
    })

    model = LinearRegressionEngine().fit(
        X,
        [2, 4, 6]
    )

    with pytest.raises(ValueError):

        model.predict(
            pd.DataFrame({
                "unknown": [4.]
            })
        )


def test_target_index_mismatch():

    X = pd.DataFrame({
        "amount": [1., 2., 3.]
    })

    y = pd.Series(
        [2, 4, 6],
        index=[2, 1, 0]
    )

    with pytest.raises(ValueError):

        LinearRegressionEngine().fit(X, y)


def test_training_scaler_not_refitted(
    regression_data
):

    X, y = regression_data

    model = LinearRegressionEngine().fit(
        X, y
    )

    original_mean = model._mean.copy()

    model.predict(X + 1000)

    np.testing.assert_array_equal(
        model._mean,
        original_mean
    )


def test_coefficient_report(regression_data):

    X, y = regression_data

    model = LinearRegressionEngine().fit(
        X, y
    )

    report = model.coefficient_report()

    assert len(report) == 3

    assert "feature" in report.columns

    assert (
        "original_scale_coefficient"
        in report.columns
    )


def test_residual_report(regression_data):

    X, y = regression_data

    model = LinearRegressionEngine().fit(
        X, y
    )

    report = model.residual_report(X, y)

    assert len(report) == len(y)

    np.testing.assert_allclose(
        report["residual"],
        0,
        atol=1e-8
    )


def test_input_not_modified(regression_data):

    X, y = regression_data

    original_X = X.copy()

    original_y = y.copy()

    LinearRegressionEngine().fit(X, y)

    np.testing.assert_array_equal(
        X,
        original_X
    )

    np.testing.assert_array_equal(
        y,
        original_y
    )


def test_coefficient_copy(regression_data):

    X, y = regression_data

    model = LinearRegressionEngine().fit(
        X, y
    )

    coefficients = model.coefficients

    coefficients[:] = 0

    assert not np.all(
        model.coefficients == 0
    )


def test_failed_refit_invalidates_model(
    regression_data
):

    X, y = regression_data

    model = LinearRegressionEngine().fit(
        X, y
    )

    with pytest.raises(ValueError):

        model.fit([[np.nan]], [1])

    with pytest.raises(RuntimeError):

        model.predict(X)


def test_polynomial_feature_limit():

    X = np.ones((20, 10))

    y = np.ones(20)

    model = LinearRegressionEngine(
        RegressionConfig(
            polynomial_degree=5,
            max_expanded_features=100
        )
    )

    with pytest.raises(ValueError):

        model.fit(X, y)


def test_lasso_sparse_coefficients():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(500, 4))

    y = 3 * X[:, 0] + 2

    model = LinearRegressionEngine(
        RegressionConfig(
            method=RegressionMethod.LASSO,
            alpha=0.2
        )
    ).fit(X, y)

    assert np.count_nonzero(
        model.coefficients
    ) == 1


def test_nonconvergence_report(regression_data):

    X, y = regression_data

    model = LinearRegressionEngine(
        RegressionConfig(
            method=RegressionMethod.GRADIENT_DESCENT,
            max_iterations=1,
            learning_rate=0.001
        )
    ).fit(X, y)

    assert not model.training_result.converged


@pytest.mark.parametrize(
    "X,y",
    [
        ([], []),
        ([1, 2], [1, 2]),
        ([[1], [2]], [1]),
        ([[1], [2]], [1, np.inf]),
        ([[1], [np.nan]], [1, 2]),
        ([[1]], [1])
    ]
)
def test_invalid_training_data(X, y):

    with pytest.raises(ValueError):

        LinearRegressionEngine().fit(X, y)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": -1},
        {"l1_ratio": 2},
        {"polynomial_degree": 0},
        {"max_iterations": 0},
        {"learning_rate": 0}
    ]
)
def test_invalid_configuration(kwargs):

    with pytest.raises(ValueError):

        RegressionConfig(**kwargs)