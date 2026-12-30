import logging
from pathlib import Path

import pandas as pd

from navy_ai.data_profile_models import DataProfile


logger = logging.getLogger(__name__)


class BankingDataLoader:

    CUSTOMER_COLUMNS = {
        "customer_id",
        "age",
        "annual_income",
        "credit_score",
        "account_type"
    }

    TRANSACTION_COLUMNS = {
        "transaction_id",
        "customer_id",
        "timestamp",
        "amount_cents",
        "transaction_type",
        "channel",
        "foreign_transaction",
        "new_device",
        "is_fraud"
    }

    @staticmethod
    def validate_columns(
        df: pd.DataFrame,
        required_columns: set[str]
    ) -> None:

        missing = required_columns - set(df.columns)

        if missing:

            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

    def load_customers(
        self,
        path: Path
    ) -> pd.DataFrame:

        df = pd.read_csv(
            path,
            dtype={
                "customer_id": "int64",
                "age": "Int16",
                "annual_income": "float64",
                "credit_score": "Int16",
                "account_type": "string"
            }
        )

        self.validate_columns(
            df,
            self.CUSTOMER_COLUMNS
        )

        logger.info(
            "Loaded %s customer rows",
            len(df)
        )

        return df

    def load_transactions(
        self,
        path: Path
    ) -> pd.DataFrame:

        df = pd.read_csv(
            path,
            dtype={
                "transaction_id": "int64",
                "customer_id": "int64",
                "amount_cents": "int64",
                "transaction_type": "string",
                "channel": "string",
                "foreign_transaction": "Int8",
                "new_device": "Int8",
                "is_fraud": "Int8"
            }
        )

        self.validate_columns(
            df,
            self.TRANSACTION_COLUMNS
        )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="raise"
        )

        logger.info(
            "Loaded %s transaction rows",
            len(df)
        )

        return df


class BankingDataExplorer:

    @staticmethod
    def profile(
        df: pd.DataFrame,
        dataset_name: str
    ) -> DataProfile:

        return DataProfile(
            dataset_name=dataset_name,
            row_count=len(df),
            column_count=len(df.columns),
            columns=df.columns.tolist(),

            data_types={
                column: str(dtype)
                for column, dtype in df.dtypes.items()
            },

            missing_values={
                column: int(count)
                for column, count
                in df.isna().sum().items()
            },

            duplicate_rows=int(
                df.duplicated().sum()
            ),

            unique_values={
                column: int(count)
                for column, count
                in df.nunique().items()
            },

            memory_bytes=int(
                df.memory_usage(deep=True).sum()
            )
        )

    @staticmethod
    def filter_transactions(
        df: pd.DataFrame,
        min_amount_cents: int = 0,
        channel: str | None = None,
        fraud_only: bool = False
    ) -> pd.DataFrame:

        if min_amount_cents < 0:

            raise ValueError(
                "Minimum amount cannot be negative"
            )

        mask = (
            df["amount_cents"] >= min_amount_cents
        )

        if channel is not None:

            mask = mask & (
                df["channel"] == channel
            )

        if fraud_only:

            mask = mask & (
                df["is_fraud"] == 1
            )

        return df.loc[
            mask.fillna(False)
        ].copy()

    @staticmethod
    def top_transactions(
        df: pd.DataFrame,
        limit: int = 10
    ) -> pd.DataFrame:

        if limit <= 0:

            raise ValueError(
                "Limit must be positive"
            )

        return df.nlargest(
            limit,
            "amount_cents"
        ).copy()

    @staticmethod
    def export_profile(
        profile: DataProfile,
        destination: Path
    ) -> None:

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        destination.write_text(
            profile.model_dump_json(indent=2),
            encoding="utf-8"
        )