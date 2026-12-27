import logging

import pandas as pd

from navy_ai.pandas_engine import BankingDataLoader


logger = logging.getLogger(__name__)


class DatasetIntegrationService:

    @staticmethod
    def clean_transactions(
        transactions: pd.DataFrame
    ) -> pd.DataFrame:

        BankingDataLoader.validate_columns(
            transactions,
            {"transaction_id", "customer_id"}
        )

        if transactions[
            ["transaction_id", "customer_id"]
        ].isna().any().any():

            raise ValueError(
                "Transaction identifiers cannot be missing"
            )

        # Remove exact duplicate records
        result = transactions.drop_duplicates().copy()

        # Reject conflicting records
        if result["transaction_id"].duplicated().any():

            raise ValueError(
                "Conflicting transaction IDs detected"
            )

        logger.info(
            "Removed %s duplicate transaction rows",
            len(transactions) - len(result)
        )

        return result

    @staticmethod
    def enrich_transactions(
        transactions: pd.DataFrame,
        customers: pd.DataFrame
    ) -> pd.DataFrame:

        BankingDataLoader.validate_columns(
            customers,
            {"customer_id"}
        )

        BankingDataLoader.validate_columns(
            transactions,
            {"customer_id"}
        )

        if customers["customer_id"].isna().any():

            raise ValueError(
                "Customer identifiers cannot be missing"
            )

        if transactions["customer_id"].isna().any():

            raise ValueError(
                "Transaction customer IDs cannot be missing"
            )

        if customers["customer_id"].duplicated().any():

            raise ValueError(
                "Duplicate customer IDs detected"
            )

        result = transactions.merge(
            customers,
            on="customer_id",
            how="left",
            validate="many_to_one",
            indicator=True
        )

        orphan_count = int(
            (result["_merge"] == "left_only").sum()
        )

        if orphan_count > 0:

            raise ValueError(
                f"Detected {orphan_count} orphan transactions"
            )

        return result.drop(columns=["_merge"])

    @staticmethod
    def combine_batches(
        batches: list[pd.DataFrame]
    ) -> pd.DataFrame:

        if not batches:

            raise ValueError(
                "At least one batch is required"
            )

        expected_columns = batches[0].columns.tolist()

        expected_types = batches[0].dtypes

        for batch in batches:

            if batch.columns.tolist() != expected_columns:

                raise ValueError(
                    "Batch column schema mismatch"
                )

            if not batch.dtypes.equals(expected_types):

                raise ValueError(
                    "Batch data type mismatch"
                )

        return pd.concat(
            batches,
            ignore_index=True
        )