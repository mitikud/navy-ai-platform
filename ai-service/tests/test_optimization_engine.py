import numpy as np
import pytest

from navy_ai.optimization_engine import (
    OptimizationEngine
)

from navy_ai.optimization_models import (
    OptimizationConfig,
    OptimizerType,
    ObjectiveType,
    StopReason
)

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)


@pytest.fixture
def regression_data():

    X = np.linspace(
        -2, 2, 100
    ).reshape(-1, 1)

    y = 2 * X[:, 0] + 1

    return X, y


@pytest.mark.parametrize(
    "optimizer",
    list(OptimizerType)
)
def test_optimizer_convergence(
    optimizer,
    regression_data
):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig(
            optimizer=optimizer,
            learning_rate=0.03,
            epochs=500,
            batch_size=None
        )
    )

    result = engine.fit(X, y)

    assert result.weights[0] == pytest.approx(
        2, abs=0.05
    )

    assert result.bias == pytest.approx(
        1, abs=0.05
    )

    assert result.best_loss < 0.01


@pytest.mark.parametrize(
    "batch_size",
    [None, 1, 16]
)
def test_batch_strategies(
    batch_size,
    regression_data
):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig(
            optimizer=OptimizerType.GRADIENT_DESCENT,
            learning_rate=0.01,
            epochs=500,
            batch_size=batch_size
        )
    )

    result = engine.fit(X, y)

    assert result.best_loss < 0.001


def test_binary_classification():

    X = np.array([
        [-3], [-2], [-1],
        [1], [2], [3]
    ], dtype=float)

    y = np.array([
        0, 0, 0,
        1, 1, 1
    ])

    engine = OptimizationEngine(
        OptimizationConfig(
            objective=ObjectiveType.BINARY_CROSS_ENTROPY,
            optimizer=OptimizerType.ADAM,
            learning_rate=0.05,
            epochs=500,
            batch_size=None
        )
    )

    result = engine.fit(X, y)

    probabilities = (
        HypothesisEngine.binary_probabilities(
            X,
            result.weights,
            result.bias
        )
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    np.testing.assert_array_equal(
        predictions,
        y
    )


def test_reproducibility(regression_data):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig(
            epochs=30,
            batch_size=16,
            random_state=42
        )
    )

    first = engine.fit(X, y)

    second = engine.fit(X, y)

    assert first == second


def test_training_history(regression_data):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig(
            epochs=10,
            batch_size=16,
            gradient_tolerance=0
        )
    )

    result = engine.fit(X, y)

    assert len(result.history) == 10

    assert result.history[-1].parameter_updates == 70


def test_early_stopping(regression_data):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig(
            epochs=100,
            patience=3,
            min_delta=1000,
            gradient_tolerance=0
        )
    )

    result = engine.fit(
        X[:80],
        y[:80],
        X[80:],
        y[80:]
    )

    assert result.stop_reason == (
        StopReason.EARLY_STOPPING
    )

    assert result.epochs_completed == 4


def test_restore_best_weights():

    X = np.array([
        [-1.0],
        [1.0]
    ])

    y_train = np.array([
        -2.0,
        2.0
    ])

    y_validation = -y_train

    engine = OptimizationEngine(
        OptimizationConfig(
            optimizer=OptimizerType.GRADIENT_DESCENT,
            learning_rate=0.1,
            batch_size=None,
            epochs=20,
            patience=3
        )
    )

    result = engine.fit(
        X,
        y_train,
        X,
        y_validation
    )

    assert result.best_epoch == 1

    assert result.weights[0] == pytest.approx(
        0.4
    )


def test_convergence_stopping():

    engine = OptimizationEngine(
        OptimizationConfig(
            epochs=100
        )
    )

    result = engine.fit(
        [[1], [2]],
        [3, 5],
        initial_weights=[2],
        initial_bias=1
    )

    assert result.stop_reason == (
        StopReason.CONVERGED
    )


def test_missing_validation(regression_data):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig(
            patience=5
        )
    )

    with pytest.raises(ValueError):

        engine.fit(X, y)


def test_incomplete_validation(regression_data):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig()
    )

    with pytest.raises(ValueError):

        engine.fit(
            X,
            y,
            X_validation=X
        )


def test_invalid_initial_weights(regression_data):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig()
    )

    with pytest.raises(ValueError):

        engine.fit(
            X,
            y,
            initial_weights=[1, 2]
        )


def test_invalid_validation_dimensions(
    regression_data
):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig()
    )

    with pytest.raises(ValueError):

        engine.fit(
            X,
            y,
            [[1, 2]],
            [1]
        )


def test_single_binary_class():

    engine = OptimizationEngine(
        OptimizationConfig(
            objective=ObjectiveType.BINARY_CROSS_ENTROPY
        )
    )

    with pytest.raises(ValueError):

        engine.fit(
            [[1], [2]],
            [1, 1]
        )


def test_gradient_clipping(regression_data):

    X, y = regression_data

    engine = OptimizationEngine(
        OptimizationConfig(
            gradient_clip_norm=1,
            epochs=20
        )
    )

    result = engine.fit(X, y)

    assert np.isfinite(result.best_loss)


def test_input_not_modified(regression_data):

    X, y = regression_data

    original_X = X.copy()

    original_y = y.copy()

    engine = OptimizationEngine(
        OptimizationConfig(
            epochs=10
        )
    )

    engine.fit(X, y)

    np.testing.assert_array_equal(
        X,
        original_X
    )

    np.testing.assert_array_equal(
        y,
        original_y
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0},
        {"epochs": 0},
        {"batch_size": 0},
        {"beta1": 1},
        {"beta2": -1},
        {"epsilon": 0}
    ]
)
def test_invalid_configuration(kwargs):

    with pytest.raises(ValueError):

        OptimizationConfig(**kwargs)