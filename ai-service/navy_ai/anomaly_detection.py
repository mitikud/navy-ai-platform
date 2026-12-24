import logging
import math

from navy_ai.statistics_math import (
    mean,
    median,
    variance,
    standard_deviation,
    data_range,
    z_score
)

from navy_ai.statistics_models import (
    StatisticalSummary,
    AnomalyResult,
    AnomalyStatus
)


logger = logging.getLogger(__name__)


class TransactionAnomalyDetector:

    def __init__(
        self,
        threshold: float = 3.0
    ):

        if not math.isfinite(threshold) or threshold <= 0:

            raise ValueError(
                "Threshold must be finite and positive"
            )

        self.threshold = threshold

        self._summary: StatisticalSummary | None = None

    def fit(
        self,
        historical_amounts: list[float]
    ) -> StatisticalSummary:

        if len(historical_amounts) < 2:

            raise ValueError(
                "At least two historical transactions are required"
            )

        average = mean(historical_amounts)

        summary = StatisticalSummary(

            count=len(historical_amounts),

            minimum=min(historical_amounts),

            maximum=max(historical_amounts),

            mean=average,

            median=median(historical_amounts),

            variance=variance(historical_amounts),

            standard_deviation=standard_deviation(
                historical_amounts
            ),

            data_range=data_range(
                historical_amounts
            )
        )

        self._summary = summary

        logger.info(
            "Statistical baseline created: count=%s",
            summary.count
        )

        return summary

    def evaluate(
        self,
        transaction_id: str,
        amount: float
    ) -> AnomalyResult:

        if self._summary is None:

            raise RuntimeError(
                "Detector must be fitted before evaluation"
            )

        if not transaction_id.strip():

            raise ValueError(
                "Transaction ID cannot be empty"
            )

        if not math.isfinite(amount):

            raise ValueError(
                "Transaction amount must be finite"
            )

        summary = self._summary

        # Handle undefined Z-score
        if summary.standard_deviation == 0:

            return AnomalyResult(

                transaction_id=transaction_id,

                amount=amount,

                historical_mean=summary.mean,

                historical_std=0,

                z_score=None,

                threshold=self.threshold,

                status=AnomalyStatus.INSUFFICIENT_VARIABILITY,

                reason=(
                    "Historical standard deviation is zero. "
                    "Z-score cannot be calculated."
                )
            )

        score = z_score(
            amount,
            summary.mean,
            summary.standard_deviation
        )

        if abs(score) >= self.threshold:

            status = AnomalyStatus.REVIEW_REQUIRED

            reason = (
                "Transaction exceeds the configured "
                "statistical deviation threshold."
            )

        else:

            status = AnomalyStatus.WITHIN_THRESHOLD

            reason = (
                "Transaction is within the configured "
                "statistical deviation threshold."
            )

        logger.info(
            "Transaction evaluation completed: status=%s",
            status.value
        )

        return AnomalyResult(

            transaction_id=transaction_id,

            amount=amount,

            historical_mean=summary.mean,

            historical_std=summary.standard_deviation,

            z_score=score,

            threshold=self.threshold,

            status=status,

            reason=reason
        )