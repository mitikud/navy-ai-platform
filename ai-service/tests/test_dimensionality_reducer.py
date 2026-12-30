import numpy as np
import pandas as pd
import pytest

from navy_ai.dimensionality_reducer import (
    DimensionalityReducer
)

from navy_ai.selection_models import (
    ReductionConfig,
    ReductionMethod
)


@pytest.fixture
def dataset():

    rng = np.random.default_rng(42)

    return pd.DataFrame(
        rng.normal(size=(100, 5)),
        columns=["a", "b", "c", "d", "e"]
    )


def create_reducer(
    method=ReductionMethod.PCA,
    n_components=2
):

    return DimensionalityReducer(
        ReductionConfig(
            method=method,
            n_components=n_components
        )
    )


@pytest.mark.parametrize(
    "method",
    [
        ReductionMethod.PCA,
        ReductionMethod.SVD
    ]
)
def test_reduced_shape(dataset, method):

    reducer = create_reducer(method)

    result = reducer.fit_transform(dataset)

    assert result.shape == (100, 2)


def test_component_names(dataset):

    reducer = create_reducer()

    result = reducer.fit_transform(dataset)

    assert result.columns.tolist() == [
        "PC1", "PC2"
    ]


def test_svd_component_names(dataset):

    reducer = create_reducer(
        ReductionMethod.SVD
    )

    result = reducer.fit_transform(dataset)

    assert result.columns.tolist() == [
        "SVD1", "SVD2"
    ]


def test_explained_variance(dataset):

    reducer = create_reducer().fit(dataset)

    report = reducer.explained_variance_report()

    assert len(report) == 2

    assert report[
        "explained_variance_ratio"
    ].between(0, 1).all()

    assert report[
        "cumulative_variance"
    ].iloc[-1] <= 1 + 1e-10


def test_component_report(dataset):

    reducer = create_reducer().fit(dataset)

    report = reducer.component_report()

    assert report.shape == (2, 5)


def test_inverse_shape(dataset):

    reducer = create_reducer()

    transformed = reducer.fit_transform(
        dataset
    )

    reconstructed = reducer.inverse_transform(
        transformed
    )

    assert reconstructed.shape == dataset.shape


def test_full_pca_reconstruction(dataset):

    reducer = create_reducer(
        n_components=5
    )

    transformed = reducer.fit_transform(
        dataset
    )

    reconstructed = reducer.inverse_transform(
        transformed
    )

    np.testing.assert_allclose(
        reconstructed.to_numpy(),
        dataset.to_numpy(),
        atol=1e-10
    )


def test_transform_before_fit(dataset):

    reducer = create_reducer()

    with pytest.raises(RuntimeError):
        reducer.transform(dataset)


def test_invalid_component_count(dataset):

    reducer = create_reducer(
        n_components=10
    )

    with pytest.raises(ValueError):
        reducer.fit(dataset)


def test_schema_mismatch(dataset):

    reducer = create_reducer().fit(dataset)

    with pytest.raises(ValueError):
        reducer.transform(
            dataset.drop(columns=["a"])
        )


def test_index_preserved(dataset):

    dataset.index = range(1000, 1100)

    reducer = create_reducer()

    result = reducer.fit_transform(dataset)

    assert result.index.equals(dataset.index)


def test_no_input_mutation(dataset):

    original = dataset.copy(deep=True)

    reducer = create_reducer()

    reducer.fit_transform(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original
    )


def test_no_refitting_on_test_data(dataset):

    reducer = create_reducer().fit(
        dataset.iloc[:80]
    )

    before = reducer.component_report()

    reducer.transform(
        dataset.iloc[80:] * 1000
    )

    pd.testing.assert_frame_equal(
        before,
        reducer.component_report()
    )


def test_constant_dataset_rejected():

    reducer = create_reducer()

    X = pd.DataFrame({
        "a": [1, 1, 1],
        "b": [2, 2, 2]
    })

    with pytest.raises(ValueError):
        reducer.fit(X)