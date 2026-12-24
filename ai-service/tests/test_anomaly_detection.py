import pytest

from navy_ai.anomaly_detection import (
    TransactionAnomalyDetector
)

from navy_ai.statistics_models import (
    AnomalyStatus
)


@pytest.fixture
def detector():

    service = TransactionAnomalyDetector(
        threshold=3.0
    )

    service.fit([
        250, 275, 300, 325, 350,
        280, 320, 290, 310, 300
    ])

    return service


def test_fit_statistics():

    detector = TransactionAnomalyDetector()

    summary = detector.fit([100, 200, 300])

    assert summary.count == 3

    assert summary.mean == 200

    assert summary.median == 200

    assert summary.minimum == 100

    assert summary.maximum == 300


def test_normal_transaction(detector):

    result = detector.evaluate(
        "TX-001",
        310
    )

    assert result.status == (
        AnomalyStatus.WITHIN_THRESHOLD
    )


def test_high_anomaly(detector):

    result = detector.evaluate(
        "TX-002",
        1000
    )

    assert result.status == (
        AnomalyStatus.REVIEW_REQUIRED
    )

    assert result.z_score > 3


def test_low_anomaly(detector):

    result = detector.evaluate(
        "TX-003",
        50
    )

    assert result.status == (
        AnomalyStatus.REVIEW_REQUIRED
    )

    assert result.z_score < -3


def test_threshold_boundary():

    detector = TransactionAnomalyDetector(
        threshold=3
    )

    detector.fit([0, 2])

    result = detector.evaluate("TX-004", 4)

    assert result.z_score == 3

    assert result.status == (
        AnomalyStatus.REVIEW_REQUIRED
    )


def test_evaluate_before_fit():

    detector = TransactionAnomalyDetector()

    with pytest.raises(RuntimeError):

        detector.evaluate("TX-001", 100)


def test_insufficient_historical_data():

    detector = TransactionAnomalyDetector()

    with pytest.raises(ValueError):

        detector.fit([100])


def test_zero_variability():

    detector = TransactionAnomalyDetector()

    detector.fit([100, 100, 100])

    result = detector.evaluate("TX-001", 200)

    assert result.z_score is None

    assert result.status == (
        AnomalyStatus.INSUFFICIENT_VARIABILITY
    )


@pytest.mark.parametrize(
    "threshold",
    [0, -1, float("nan"), float("inf")]
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        TransactionAnomalyDetector(threshold)


def test_invalid_transaction_amount(detector):

    with pytest.raises(ValueError):

        detector.evaluate(
            "TX-001",
            float("nan")
        )


def test_empty_transaction_id(detector):

    with pytest.raises(ValueError):

        detector.evaluate("", 100)


def test_evaluation_does_not_change_baseline(detector):

    first = detector.evaluate("TX-001", 310)

    detector.evaluate("TX-002", 10000)

    second = detector.evaluate("TX-003", 310)

    assert first.z_score == second.z_score