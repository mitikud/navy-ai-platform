import numpy as np
import pandas as pd
import pytest

from navy_ai.pipeline_models import PipelineConfig

from navy_ai.preprocessing_pipeline import (
    PreprocessingPipeline
)

from navy_ai.selection_models import (
    SelectionConfig,
    SelectionMethod,
    ReductionConfig,
    ReductionMethod
)


@pytest.fixture
def dataset():

    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "amount": rng.uniform(100, 10000, 200),
        "count": rng.poisson(5, 200),
        "channel": rng.choice(
            ["WEB", "MOBILE", "BRANCH"],
            200
        ),
        "device": rng.binomial(1, 0.2, 200)
    })

    y = (X["amount"] > 5000).astype(int)

    X.loc[0, "amount"] = np.nan

    return X, y


def create_config(**kwargs):

    return PipelineConfig(
        numerical_features=(
            "amount",
            "count"
        ),
        categorical_features=(
            "channel",
        ),
        binary_features=(
            "device",
        ),
        outlier_features=(
            "amount",
        ),
        log_features=(
            "amount",
            "count"
        ),
        **kwargs
    )


def test_pipeline_fit_transform(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    )

    result = pipeline.fit_transform(X, y)

    assert len(result) == len(X)

    assert np.isfinite(
        result.to_numpy(dtype=float)
    ).all()


def test_output_schema_consistency(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    )

    train = pipeline.fit_transform(
        X.iloc[:150],
        y.iloc[:150]
    )

    test = pipeline.transform(
        X.iloc[150:]
    )

    assert train.columns.tolist() == (
        test.columns.tolist()
    )


def test_unknown_category(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    test = X.iloc[:2].copy()

    test["channel"] = "UNKNOWN_CHANNEL"

    result = pipeline.transform(test)

    assert len(result) == 2

    assert np.isfinite(
        result.to_numpy(dtype=float)
    ).all()


def test_index_preserved(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    test = X.iloc[:5].copy()

    test.index = range(1000, 1005)

    result = pipeline.transform(test)

    assert result.index.equals(test.index)


def test_input_not_mutated(dataset):

    X, y = dataset

    original = X.copy(deep=True)

    pipeline = PreprocessingPipeline(
        create_config()
    )

    pipeline.fit_transform(X, y)

    pd.testing.assert_frame_equal(
        X,
        original
    )


def test_transform_before_fit(dataset):

    X, _ = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    )

    with pytest.raises(RuntimeError):

        pipeline.transform(X)


def test_missing_feature(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    with pytest.raises(ValueError):

        pipeline.transform(
            X.drop(columns=["amount"])
        )


def test_target_leakage_rejected(dataset):

    X, y = dataset

    X["is_fraud"] = y

    pipeline = PreprocessingPipeline(
        create_config()
    )

    with pytest.raises(ValueError):

        pipeline.fit(X, y)


def test_target_alignment(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    )

    with pytest.raises(ValueError):

        pipeline.fit(
            X,
            y.sort_index(ascending=False)
        )


def test_feature_selection(dataset):

    X, y = dataset

    config = create_config(
        selection=SelectionConfig(
            method=SelectionMethod.RANDOM_FOREST,
            k=4
        )
    )

    pipeline = PreprocessingPipeline(config)

    result = pipeline.fit_transform(X, y)

    assert result.shape == (200, 4)


def test_dimensionality_reduction(dataset):

    X, y = dataset

    config = create_config(
        reduction=ReductionConfig(
            method=ReductionMethod.PCA,
            n_components=2
        )
    )

    pipeline = PreprocessingPipeline(config)

    result = pipeline.fit_transform(X, y)

    assert result.shape == (200, 2)

    assert result.columns.tolist() == [
        "PC1",
        "PC2"
    ]


def test_selection_and_reduction(dataset):

    X, y = dataset

    config = create_config(
        selection=SelectionConfig(
            method=SelectionMethod.RANDOM_FOREST,
            k=4
        ),
        reduction=ReductionConfig(
            method=ReductionMethod.PCA,
            n_components=2
        )
    )

    pipeline = PreprocessingPipeline(config)

    result = pipeline.fit_transform(X, y)

    assert result.shape == (200, 2)


def test_metadata(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    metadata = pipeline.metadata()

    assert metadata["training_rows"] == 200

    assert metadata["input_feature_count"] == 4

    assert metadata["version"] == "1.0.0"


def test_imputation_report(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    reports = pipeline.reports()

    assert "imputation" in reports

    assert len(reports["imputation"]) == 2


def test_no_refitting_on_inference(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    before = pipeline.reports()["imputation"]

    test = X.iloc[:5].copy()

    test["amount"] = 100000000

    pipeline.transform(test)

    after = pipeline.reports()["imputation"]

    pd.testing.assert_frame_equal(
        before,
        after
    )


def test_failed_refit_invalidates_state(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    with pytest.raises(ValueError):

        pipeline.fit(
            X.drop(columns=["amount"]),
            y
        )

    with pytest.raises(RuntimeError):

        pipeline.transform(X)


def test_single_transaction_inference(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    result = pipeline.transform(
        X.iloc[[10]]
    )

    assert result.shape[0] == 1


def test_reordered_input_columns(dataset):

    X, y = dataset

    pipeline = PreprocessingPipeline(
        create_config()
    ).fit(X, y)

    first = pipeline.transform(X)

    second = pipeline.transform(
        X[X.columns[::-1]]
    )

    pd.testing.assert_frame_equal(
        first,
        second
    )