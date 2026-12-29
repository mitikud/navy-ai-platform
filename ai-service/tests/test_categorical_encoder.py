import pandas as pd
import pytest

from navy_ai.categorical_encoder import (
    CategoricalEncoder
)

from navy_ai.encoding_models import (
    EncodingConfig,
    EncodingMethod
)


@pytest.fixture
def train():

    return pd.DataFrame({

        "channel": [
            "MOBILE", "WEB", "ATM", "MOBILE"
        ],

        "account_type": [
            "CHECKING",
            "SAVINGS",
            "CHECKING",
            "CHECKING"
        ],

        "risk": [
            "LOW", "MEDIUM", "HIGH", "LOW"
        ]
    })


@pytest.fixture
def encoder():

    return CategoricalEncoder([

        EncodingConfig(
            column="channel",
            method=EncodingMethod.ONE_HOT
        ),

        EncodingConfig(
            column="account_type",
            method=EncodingMethod.FREQUENCY
        ),

        EncodingConfig(
            column="risk",
            method=EncodingMethod.ORDINAL,

            ordinal_categories=(
                "LOW", "MEDIUM", "HIGH"
            )
        )
    ])


def test_one_hot_encoding(encoder, train):

    result = encoder.fit_transform(train)

    assert result.loc[0, "channel_MOBILE"] == 1

    assert result.loc[0, "channel_WEB"] == 0


def test_frequency_encoding(encoder, train):

    result = encoder.fit_transform(train)

    assert result.loc[
        0, "account_type_frequency"
    ] == pytest.approx(0.75)


def test_ordinal_encoding(encoder, train):

    result = encoder.fit_transform(train)

    assert result["risk_ordinal"].tolist() == [
        0, 1, 2, 0
    ]


def test_unknown_channel(encoder, train):

    encoder.fit(train)

    test = train.iloc[:1].copy()

    test["channel"] = "VOICE"

    result = encoder.transform(test)

    assert result.loc[
        0, "channel___UNKNOWN__"
    ] == 1


def test_missing_channel(encoder, train):

    encoder.fit(train)

    test = train.iloc[:1].copy()

    test["channel"] = None

    result = encoder.transform(test)

    assert result.loc[
        0, "channel___MISSING__"
    ] == 1


def test_unknown_frequency(encoder, train):

    encoder.fit(train)

    test = train.iloc[:1].copy()

    test["account_type"] = "BUSINESS"

    result = encoder.transform(test)

    assert result.loc[
        0, "account_type_frequency"
    ] == 0.0


def test_unknown_ordinal(encoder, train):

    encoder.fit(train)

    test = train.iloc[:1].copy()

    test["risk"] = "CRITICAL"

    result = encoder.transform(test)

    assert result.loc[
        0, "risk_ordinal"
    ] == -1


def test_missing_ordinal(encoder, train):

    encoder.fit(train)

    test = train.iloc[:1].copy()

    test["risk"] = None

    result = encoder.transform(test)

    assert result.loc[
        0, "risk_ordinal"
    ] == -2


def test_stable_feature_schema(encoder, train):

    X_train = encoder.fit_transform(train)

    X_test = encoder.transform(
        train.iloc[:1]
    )

    assert X_train.columns.equals(
        X_test.columns
    )


def test_no_missing_output(encoder, train):

    result = encoder.fit_transform(train)

    assert not result.isna().any().any()


def test_transform_before_fit(encoder, train):

    with pytest.raises(RuntimeError):

        encoder.transform(train)


def test_missing_column(encoder, train):

    with pytest.raises(ValueError):

        encoder.fit(
            train.drop(columns=["channel"])
        )


def test_empty_dataset(encoder, train):

    with pytest.raises(ValueError):

        encoder.fit(train.iloc[:0])


def test_duplicate_configuration():

    config = EncodingConfig(
        column="channel",
        method=EncodingMethod.ONE_HOT
    )

    with pytest.raises(ValueError):

        CategoricalEncoder([
            config, config
        ])


def test_missing_ordinal_configuration():

    with pytest.raises(ValueError):

        EncodingConfig(
            column="risk",
            method=EncodingMethod.ORDINAL
        )


def test_invalid_ordinal_training_value(
    encoder,
    train
):

    train.loc[0, "risk"] = "INVALID"

    with pytest.raises(ValueError):

        encoder.fit(train)


def test_original_not_modified(encoder, train):

    original = train.copy(deep=True)

    encoder.fit_transform(train)

    pd.testing.assert_frame_equal(
        train,
        original
    )


def test_no_frequency_leakage(encoder, train):

    encoder.fit(train)

    test = pd.DataFrame({

        "channel": ["WEB"] * 100,

        "account_type": ["SAVINGS"] * 100,

        "risk": ["LOW"] * 100
    })

    result = encoder.transform(test)

    assert (
        result["account_type_frequency"] == 0.25
    ).all()


def test_unknown_report(encoder, train):

    encoder.fit(train)

    test = train.iloc[:2].copy()

    test["channel"] = [
        "VOICE", None
    ]

    report = encoder.unknown_report(test)

    assert report.loc[
        "channel", "unknown_count"
    ] == 1

    assert report.loc[
        "channel", "missing_count"
    ] == 1

    assert report.loc[
        "channel", "unknown_percentage"
    ] == 50


def test_index_preserved(encoder, train):

    train.index = [101, 102, 103, 104]

    result = encoder.fit_transform(train)

    assert result.index.equals(train.index)


def test_reserved_category_rejected(
    encoder,
    train
):

    train.loc[0, "channel"] = "__UNKNOWN__"

    with pytest.raises(ValueError):

        encoder.fit(train)


def test_numeric_category_rejected(
    encoder,
    train
):

    train["channel"] = [1, 2, 3, 4]

    with pytest.raises(ValueError):

        encoder.fit(train)


def test_feature_names_are_protected(
    encoder,
    train
):

    encoder.fit(train)

    names = encoder.feature_names

    names.clear()

    assert len(encoder.feature_names) > 0


def test_failed_refit_invalidates_encoder(
    encoder,
    train
):

    encoder.fit(train)

    with pytest.raises(ValueError):

        encoder.fit(
            train.drop(columns=["channel"])
        )

    with pytest.raises(RuntimeError):

        encoder.transform(train)