import numpy as np
import pytest

from navy_ai.numpy_scaler import NumPyStandardScaler


@pytest.fixture
def dataset():

    return np.array([
        [10, 100],
        [20, 200],
        [30, 300]
    ], dtype=np.float64)


def test_fit_transform(dataset):

    scaler = NumPyStandardScaler()

    result = scaler.fit_transform(dataset)

    np.testing.assert_allclose(
        result.mean(axis=0),
        [0, 0],
        atol=1e-10
    )

    np.testing.assert_allclose(
        result.std(axis=0),
        [1, 1]
    )


def test_inverse_transform(dataset):

    scaler = NumPyStandardScaler()

    scaled = scaler.fit_transform(dataset)

    recovered = scaler.inverse_transform(scaled)

    np.testing.assert_allclose(
        recovered,
        dataset
    )


def test_transform_before_fit():

    scaler = NumPyStandardScaler()

    with pytest.raises(RuntimeError):

        scaler.transform([[1, 2]])


def test_constant_feature():

    scaler = NumPyStandardScaler()

    result = scaler.fit_transform([
        [10, 5],
        [20, 5],
        [30, 5]
    ])

    np.testing.assert_array_equal(
        result[:, 1],
        [0, 0, 0]
    )


def test_feature_count_mismatch(dataset):

    scaler = NumPyStandardScaler().fit(dataset)

    with pytest.raises(ValueError):

        scaler.transform([[1, 2, 3]])


def test_transform_does_not_refit(dataset):

    scaler = NumPyStandardScaler().fit(dataset)

    original_mean = scaler.mean_

    scaler.transform([[1000, 2000]])

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean
    )


def test_parameter_memory_protection(dataset):

    scaler = NumPyStandardScaler().fit(dataset)

    mean = scaler.mean_

    mean[0] = 999

    assert scaler.mean_[0] == 20


def test_original_dataset_unchanged(dataset):

    original = dataset.copy()

    scaler = NumPyStandardScaler()

    scaler.fit_transform(dataset)

    np.testing.assert_array_equal(
        dataset,
        original
    )