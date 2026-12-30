import numpy as np
import pandas as pd
import pytest

from navy_ai.feature_transformer import (
    FeatureTransformer
)

from navy_ai.transformation_models import (
    TransformationConfig,
    TransformationMethod
)


@pytest.fixture
def train():

    return pd.DataFrame({
        "amount": [100, 200, 300, 400, 500]
    })


def create_transformer(method, **kwargs):

    return FeatureTransformer([

        TransformationConfig(
            column="amount",
            method=method,
            **kwargs
        )
    ])


def test_standard_scaler(train):

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    result = transformer.fit_transform(train)

    assert result["amount"].mean() == pytest.approx(0)

    assert result["amount"].std(
        ddof=0
    ) == pytest.approx(1)


def test_min_max_scaler(train):

    transformer = create_transformer(
        TransformationMethod.MIN_MAX
    )

    result = transformer.fit_transform(train)

    assert result["amount"].min() == pytest.approx(0)

    assert result["amount"].max() == pytest.approx(1)


def test_robust_scaler(train):

    transformer = create_transformer(
        TransformationMethod.ROBUST
    )

    result = transformer.fit_transform(train)

    assert result["amount"].median() == pytest.approx(0)

    assert result.iloc[-1]["amount"] == pytest.approx(1)


def test_max_abs_scaler(train):

    transformer = create_transformer(
        TransformationMethod.MAX_ABS
    )

    result = transformer.fit_transform(train)

    assert result.iloc[-1]["amount"] == pytest.approx(1)


def test_log1p(train):

    transformer = create_transformer(
        TransformationMethod.LOG1P
    )

    result = transformer.fit_transform(train)

    np.testing.assert_allclose(
        result["amount"],
        np.log1p(train["amount"])
    )


def test_log1p_zero():

    df = pd.DataFrame({
        "amount": [0, 100]
    })

    transformer = create_transformer(
        TransformationMethod.LOG1P
    )

    result = transformer.fit_transform(df)

    assert result.iloc[0]["amount"] == 0


def test_negative_log_rejected():

    df = pd.DataFrame({
        "amount": [-10, 100]
    })

    transformer = create_transformer(
        TransformationMethod.LOG1P
    )

    with pytest.raises(ValueError):

        transformer.fit(df)


def test_box_cox(train):

    transformer = create_transformer(
        TransformationMethod.BOX_COX
    )

    result = transformer.fit_transform(train)

    assert np.isfinite(
        result.to_numpy()
    ).all()


def test_box_cox_zero_rejected():

    df = pd.DataFrame({
        "amount": [0, 100, 200]
    })

    transformer = create_transformer(
        TransformationMethod.BOX_COX
    )

    with pytest.raises(ValueError):

        transformer.fit(df)


def test_yeo_johnson_signed_values():

    df = pd.DataFrame({
        "amount": [-100, -10, 0, 10, 500]
    })

    transformer = create_transformer(
        TransformationMethod.YEO_JOHNSON
    )

    result = transformer.fit_transform(df)

    assert np.isfinite(
        result.to_numpy()
    ).all()


def test_quantile_uniform(train):

    transformer = create_transformer(
        TransformationMethod.QUANTILE_UNIFORM
    )

    result = transformer.fit_transform(train)

    assert result["amount"].between(0, 1).all()


def test_quantile_normal(train):

    transformer = create_transformer(
        TransformationMethod.QUANTILE_NORMAL
    )

    result = transformer.fit_transform(train)

    assert np.isfinite(
        result.to_numpy()
    ).all()


def test_passthrough(train):

    transformer = create_transformer(
        TransformationMethod.PASSTHROUGH
    )

    result = transformer.fit_transform(train)

    np.testing.assert_array_equal(
        result["amount"],
        train["amount"]
    )


@pytest.mark.parametrize(
    "method",
    [
        TransformationMethod.STANDARD,
        TransformationMethod.MIN_MAX,
        TransformationMethod.ROBUST,
        TransformationMethod.MAX_ABS,
        TransformationMethod.LOG1P,
        TransformationMethod.BOX_COX,
        TransformationMethod.YEO_JOHNSON,
        TransformationMethod.PASSTHROUGH
    ]
)
def test_inverse_transformation(train, method):

    transformer = create_transformer(method)

    result = transformer.fit_transform(train)

    restored = transformer.inverse_transform(
        result
    )

    np.testing.assert_allclose(
        restored.to_numpy(),
        train.to_numpy(),
        rtol=1e-6,
        atol=1e-6
    )


def test_no_data_leakage(train):

    transformer = create_transformer(
        TransformationMethod.MIN_MAX
    )

    transformer.fit(train)

    test = pd.DataFrame({
        "amount": [900]
    })

    result = transformer.transform(test)

    assert result.iloc[0]["amount"] == pytest.approx(2)


def test_min_max_clipping(train):

    transformer = create_transformer(
        TransformationMethod.MIN_MAX,
        clip=True
    )

    transformer.fit(train)

    result = transformer.transform(
        pd.DataFrame({"amount": [900]})
    )

    assert result.iloc[0]["amount"] == 1


def test_transform_before_fit(train):

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    with pytest.raises(RuntimeError):

        transformer.transform(train)


def test_missing_values_rejected():

    df = pd.DataFrame({
        "amount": [100, np.nan]
    })

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    with pytest.raises(ValueError):

        transformer.fit(df)


def test_infinite_values_rejected():

    df = pd.DataFrame({
        "amount": [100, np.inf]
    })

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    with pytest.raises(ValueError):

        transformer.fit(df)


def test_missing_column():

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    with pytest.raises(ValueError):

        transformer.fit(
            pd.DataFrame({"income": [100]})
        )


def test_non_numeric_column():

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    with pytest.raises(ValueError):

        transformer.fit(
            pd.DataFrame({"amount": ["INVALID"]})
        )


def test_empty_dataset(train):

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    with pytest.raises(ValueError):

        transformer.fit(train.iloc[:0])


def test_constant_standard_feature():

    df = pd.DataFrame({
        "amount": [100, 100, 100]
    })

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    result = transformer.fit_transform(df)

    assert (result["amount"] == 0).all()


def test_constant_power_feature_rejected():

    df = pd.DataFrame({
        "amount": [100, 100, 100]
    })

    transformer = create_transformer(
        TransformationMethod.BOX_COX
    )

    with pytest.raises(ValueError):

        transformer.fit(df)


def test_original_not_modified(train):

    original = train.copy(deep=True)

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    transformer.fit_transform(train)

    pd.testing.assert_frame_equal(
        train,
        original
    )


def test_index_preserved(train):

    train.index = [101, 102, 103, 104, 105]

    transformer = create_transformer(
        TransformationMethod.STANDARD
    )

    result = transformer.fit_transform(train)

    assert result.index.equals(train.index)


def test_invalid_feature_range():

    with pytest.raises(ValueError):

        TransformationConfig(
            column="amount",
            method=TransformationMethod.MIN_MAX,
            feature_range=(1, 0)
        )


def test_duplicate_configuration():

    config = TransformationConfig(
        column="amount",
        method=TransformationMethod.STANDARD
    )

    with pytest.raises(ValueError):

        FeatureTransformer([config, config])


def test_report(train):

    transformer = create_transformer(
        TransformationMethod.STANDARD
    ).fit(train)

    report = transformer.report(train)

    assert report.loc[
        "amount", "original_mean"
    ] == pytest.approx(300)

    assert report.loc[
        "amount", "transformed_mean"
    ] == pytest.approx(0)


def test_quantile_inverse_rejected(train):

    transformer = create_transformer(
        TransformationMethod.QUANTILE_UNIFORM
    )

    result = transformer.fit_transform(train)

    with pytest.raises(ValueError):

        transformer.inverse_transform(result)


def test_failed_refit_invalidates_transformer(train):

    transformer = create_transformer(
        TransformationMethod.STANDARD
    ).fit(train)

    with pytest.raises(ValueError):

        transformer.fit(
            pd.DataFrame({"invalid": [1]})
        )

    with pytest.raises(RuntimeError):

        transformer.transform(train)


def test_multiple_features():

    df = pd.DataFrame({
        "amount": [100, 200, 300],
        "count": [0, 1, 2]
    })

    transformer = FeatureTransformer([

        TransformationConfig(
            column="amount",
            method=TransformationMethod.STANDARD
        ),

        TransformationConfig(
            column="count",
            method=TransformationMethod.LOG1P
        )
    ])

    result = transformer.fit_transform(df)

    assert result.columns.tolist() == [
        "amount", "count"
    ]

    assert result.shape == (3, 2)