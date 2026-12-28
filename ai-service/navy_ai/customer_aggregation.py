import numpy as np
import pandas as pd

from pandas.api.types import is_integer_dtype

from navy_ai.pandas_engine import BankingDataLoader


class CustomerAggregationEngine:

    CHANNELS = [
        "ATM",
        "BRANCH",
        "MOBILE",
        "WEB"
    ]

    REQUIRED_COLUMNS = {
        "transaction_id",
        "customer_id",
        "amount_cents",
        "channel"
    }

    @classmethod
    def validate_transactions(
        cls,
        df: pd.DataFrame
    ) -> None:

        BankingDataLoader.validate_columns(
            df,
            cls.REQUIRED_COLUMNS
        )

        if df[
            ["transaction_id", "customer_id", "amount_cents"]
        ].isna().any().any():

            raise ValueError(
                "Required transaction values cannot be missing"
            )

        if df["transaction_id"].duplicated().any():

            raise ValueError(
                "Transaction IDs must be unique"
            )

        if not is_integer_dtype(df["amount_cents"]):

            raise ValueError(
                "Transaction amounts must use integer cents"
            )

        if (df["amount_cents"] < 0).any():

            raise ValueError(
                "Transaction amounts cannot be negative"
            )

    @classmethod
    def summarize_customers(
        cls,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        cls.validate_transactions(df)

        working = df.assign(
            is_high_value=(
                df["amount_cents"] >= 100000
            ).astype("int8")
        )

        result = working.groupby(
            "customer_id",
            as_index=False
        ).agg(
            transaction_count=("transaction_id", "size"),
            total_amount_cents=("amount_cents", "sum"),
            average_amount_cents=("amount_cents", "mean"),
            median_amount_cents=("amount_cents", "median"),
            minimum_amount_cents=("amount_cents", "min"),
            maximum_amount_cents=("amount_cents", "max"),
            amount_std_cents=("amount_cents", "std"),
            unique_channels=("channel", "nunique"),
            high_value_count=("is_high_value", "sum")
        )

        # Sample standard deviation is undefined
        # for customers with only one transaction.
        result["amount_std_cents"] = (
            result["amount_std_cents"].fillna(0.0)
        )

        result["high_value_ratio"] = (
            result["high_value_count"]
            / result["transaction_count"]
        )

        return result

    @classmethod
    def channel_features(
        cls,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        cls.validate_transactions(df)

        working = df.copy()

        # Preserve unknown and missing channels
        working["channel"] = working["channel"].where(
            working["channel"].isin(cls.CHANNELS),
            "UNKNOWN"
        )

        expected_channels = [
            *cls.CHANNELS,
            "UNKNOWN"
        ]

        spending = pd.pivot_table(
            working,
            index="customer_id",
            columns="channel",
            values="amount_cents",
            aggfunc="sum",
            fill_value=0
        )

        spending = spending.reindex(
            columns=expected_channels,
            fill_value=0
        )

        spending = spending.add_prefix(
            "spending_"
        ).add_suffix("_cents")

        frequency = pd.crosstab(
            working["customer_id"],
            working["channel"]
        )

        frequency = frequency.reindex(
            columns=expected_channels,
            fill_value=0
        )

        frequency = frequency.add_prefix(
            "count_"
        )

        result = spending.join(
            frequency,
            how="outer",
            validate="one_to_one"
        )

        result.columns.name = None

        return result.reset_index()

    @classmethod
    def build_features(
        cls,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        summary = cls.summarize_customers(df)

        channels = cls.channel_features(df)

        return summary.merge(
            channels,
            on="customer_id",
            how="left",
            validate="one_to_one"
        )

    @classmethod
    def add_snapshot_deviation(
        cls,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        cls.validate_transactions(df)

        result = df.copy()

        result["customer_average_cents"] = (
            result.groupby("customer_id")[
                "amount_cents"
            ].transform("mean")
        )

        result["amount_deviation_cents"] = (
            result["amount_cents"]
            - result["customer_average_cents"]
        )

        denominator = result[
            "customer_average_cents"
        ].replace(0, np.nan)

        result["amount_ratio"] = (
            result["amount_cents"] / denominator
        )

        return result