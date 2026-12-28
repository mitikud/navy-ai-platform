import numpy as np
import pytest

from navy_ai.array_manipulation import (
    combine_datasets,
    create_batches,
    create_feature_matrix,
    filter_rows,
    filter_transactions,
    flatten_dataset,
    reshape_dataset,
    select_features
)


@pytest.fixture
def dataset():

    return np.array([
        [25, 45000, 650],
        [35, 75000, 720],
        [45, 95000, 780],
        [55, 120000, 800]
    ], dtype=np.float64)


def test_filter_transactions():

    result = filter_transactions(
        [100, 1500, 250, 3000],
        minimum=1000
    )

    np.testing.assert_array_equal(
        result,
        [1500, 3000]
    )


def test_filter_transaction_range():

    result = filter_transactions(
        [100, 1500, 3000, 5000],
        minimum=1000,
        maximum=4000
    )

    np.testing.assert_array_equal(
        result,
        [1500, 3000]
    )


def test_no_matching_transactions():

    result = filter_transactions(
        [100, 200],
        minimum=1000
    )

    assert result.size == 0


def test_invalid_transaction_range():

    with pytest.raises(ValueError):

        filter_transactions(
            [100, 200],
            minimum=500,
            maximum=100
        )


def test_invalid_threshold():

    with pytest.raises(ValueError):

        filter_transactions(
            [100, 200],
            minimum=np.nan
        )


def test_select_features(dataset):

    result = select_features(
        dataset,
        [0, 2]
    )

    expected = [
        [25, 650],
        [35, 720],
        [45, 780],
        [55, 800]
    ]

    np.testing.assert_array_equal(
        result,
        expected
    )


def test_invalid_feature_index(dataset):

    with pytest.raises(ValueError):

        select_features(dataset, [3])


def test_empty_feature_selection(dataset):

    with pytest.raises(ValueError):

        select_features(dataset, [])


def test_filter_rows(dataset):

    result = filter_rows(
        dataset,
        feature_index=2,
        minimum=750
    )

    assert result.shape == (2, 3)

    np.testing.assert_array_equal(
        result[:, 2],
        [780, 800]
    )


def test_invalid_row_filter_index(dataset):

    with pytest.raises(ValueError):

        filter_rows(dataset, 5, 100)


def test_combine_datasets():

    result = combine_datasets([
        [[1, 2], [3, 4]],
        [[5, 6]]
    ])

    assert result.shape == (3, 2)

    np.testing.assert_array_equal(
        result,
        [[1, 2], [3, 4], [5, 6]]
    )


def test_combine_incompatible_datasets():

    with pytest.raises(ValueError):

        combine_datasets([
            [[1, 2]],
            [[3, 4, 5]]
        ])


def test_combine_empty_datasets():

    with pytest.raises(ValueError):

        combine_datasets([])


def test_create_feature_matrix():

    result = create_feature_matrix([
        [25, 35],
        [45000, 75000],
        [650, 720]
    ])

    assert result.shape == (2, 3)


def test_incompatible_feature_lengths():

    with pytest.raises(ValueError):

        create_feature_matrix([
            [1, 2],
            [3, 4, 5]
        ])


def test_create_batches(dataset):

    batches = create_batches(
        dataset,
        batch_size=2
    )

    assert len(batches) == 2

    assert batches[0].shape == (2, 3)
    assert batches[1].shape == (2, 3)


def test_unequal_final_batch(dataset):

    batches = create_batches(
        dataset,
        batch_size=3
    )

    assert len(batches) == 2

    assert batches[0].shape == (3, 3)
    assert batches[1].shape == (1, 3)


def test_invalid_batch_size(dataset):

    with pytest.raises(ValueError):

        create_batches(dataset, 0)


def test_batch_memory_isolation(dataset):

    batches = create_batches(
        dataset,
        batch_size=2
    )

    batches[0][0, 0] = 999

    assert dataset[0, 0] == 25

    assert not np.shares_memory(
        dataset,
        batches[0]
    )


def test_reshape_dataset(dataset):

    result = reshape_dataset(
        dataset,
        (2, 2, 3)
    )

    assert result.shape == (2, 2, 3)


def test_invalid_reshape(dataset):

    with pytest.raises(ValueError):

        reshape_dataset(dataset, (5, 3))


def test_flatten_dataset(dataset):

    result = flatten_dataset(dataset)

    assert result.shape == (12,)


def test_feature_selection_memory_isolation(dataset):

    result = select_features(
        dataset,
        [0, 2]
    )

    result[0, 0] = 999

    assert dataset[0, 0] == 25