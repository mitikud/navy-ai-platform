import logging

import numpy as np
import pandas as pd

from navy_ai.customer_aggregation import (
    CustomerAggregationEngine
)


logger = logging.getLogger(__name__)


class TemporalFeatureEngine:

    REQUIRED_COLUMNS = {
        "transaction_id",
        "customer_id",
        "timestamp",
        "amount_cents",
        "channel"
    }

    WINDOWS = {
        "5min": "5min",
        "1h": "1h",
        "24h": "24h"
    }

    @classmethod
    def prepare_transactions(
        cls,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        missing = (
            cls.REQUIRED_COLUMNS - set(df.columns)
        )

        if missing:

            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        CustomerAggregationEngine.validate_transactions(
            df
        )

        if df.empty:

            raise ValueError(
                "Transactions cannot be empty"
            )

        result = df.copy()

        # Normalize timestamps to UTC
        result["timestamp"] = pd.to_datetime(
            result["timestamp"],
            utc=True,
            errors="raise"
        )

        if result["timestamp"].isna().any():

            raise ValueError(
                "Transaction timestamps cannot be missing"
            )

        # Reject ambiguous transaction ordering
        duplicate_times = result.duplicated(
            subset=["customer_id", "timestamp"]
        )

        if duplicate_times.any():

            raise ValueError(
                "Customer transactions must have "
                "unique timestamps for this implementation"
            )

        return result.sort_values(
            ["customer_id", "timestamp"]
        ).reset_index(drop=True)

    @staticmethod
    def _add_lag_features(
        df: pd.DataFrame
    ) -> pd.DataFrame:

        result = df.copy()

        grouped = result.groupby(
            "customer_id",
            sort=False
        )

        result["previous_amount_cents"] = (
            grouped["amount_cents"].shift(1)
        )

        result["amount_difference_cents"] = (
            result["amount_cents"]
            - result["previous_amount_cents"]
        )

        result["seconds_since_previous"] = (
            grouped["timestamp"]
            .diff()
            .dt.total_seconds()
        )

        return result

    @staticmethod
    def _add_historical_features(
        df: pd.DataFrame
    ) -> pd.DataFrame:

        result = df.copy()

        grouped = result.groupby(
            "customer_id",
            sort=False
        )

        # Number of previous transactions
        result["historical_count"] = (
            grouped.cumcount()
        )

        # Historical mean
        result["historical_mean_cents"] = (
            grouped["amount_cents"].transform(
                lambda values:
                    values.shift(1)
                    .expanding(min_periods=1)
                    .mean()
            )
        )

        # Historical standard deviation
        result["historical_std_cents"] = (
            grouped["amount_cents"].transform(
                lambda values:
                    values.shift(1)
                    .expanding(min_periods=2)
                    .std()
            )
        )

        # Mean of previous five transactions
        result["rolling_mean_5_cents"] = (
            grouped["amount_cents"].transform(
                lambda values:
                    values.shift(1)
                    .rolling(5, min_periods=1)
                    .mean()
            )
        )

        # Maximum of previous five transactions
        result["rolling_max_5_cents"] = (
            grouped["amount_cents"].transform(
                lambda values:
                    values.shift(1)
                    .rolling(5, min_periods=1)
                    .max()
            )
        )

        # Exponentially weighted historical mean
        result["historical_ewma_cents"] = (
            grouped["amount_cents"].transform(
                lambda values:
                    values.shift(1)
                    .ewm(alpha=0.3, adjust=False)
                    .mean()
            )
        )

        return result

    @classmethod
    def _add_velocity_features(
        cls,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        result = df.copy()

        # Initialize stable output columns
        for suffix in cls.WINDOWS:

            result[f"count_{suffix}"] = 0

            result[f"spending_{suffix}_cents"] = 0.0

        # Calculate time windows per customer
        for _, customer in result.groupby(
            "customer_id",
            sort=False
        ):

            for suffix, window in cls.WINDOWS.items():

                rolling = customer.rolling(
                    window,
                    on="timestamp",
                    closed="left",
                    min_periods=0
                )["amount_cents"]

                counts = rolling.count()

                spending = rolling.sum()

                result.loc[
                    customer.index,
                    f"count_{suffix}"
                ] = counts.to_numpy(dtype="int64")

                result.loc[
                    customer.index,
                    f"spending_{suffix}_cents"
                ] = spending.to_numpy()

        return result

    @staticmethod
    def _add_deviation_features(
        df: pd.DataFrame
    ) -> pd.DataFrame:

        result = df.copy()

        mean = result["historical_mean_cents"]

        std = result["historical_std_cents"]

        result["historical_deviation_cents"] = (
            result["amount_cents"] - mean
        )

        # Avoid division by zero
        safe_mean = mean.replace(0, np.nan)

        safe_std = std.replace(0, np.nan)

        result["historical_amount_ratio"] = (
            result["amount_cents"] / safe_mean
        )

        result["historical_zscore"] = (
            result["historical_deviation_cents"]
            / safe_std
        )

        # Explicit missing-history indicator
        result["has_history"] = (
            result["historical_count"] > 0
        ).astype("int8")

        return result

    @classmethod
    def build_features(
        cls,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        result = cls.prepare_transactions(df)

        result = cls._add_lag_features(result)

        result = cls._add_historical_features(result)

        result = cls._add_velocity_features(result)

        result = cls._add_deviation_features(result)

        logger.info(
            "Generated temporal features for %s transactions",
            len(result)
        )

        return result