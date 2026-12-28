import pandas as pd


class BankingAnalytics:

    @staticmethod
    def transaction_summary(
        df: pd.DataFrame
    ) -> dict:

        # Remove exact duplicate records before
        # calculating transaction-level statistics.
        clean = df.drop_duplicates()

        if clean["transaction_id"].duplicated().any():

            raise ValueError(
                "Conflicting transaction IDs detected"
            )

        if clean.empty:

            return {
                "transaction_count": 0,
                "total_amount_cents": 0,
                "average_amount_cents": None,
                "median_amount_cents": None,
                "fraud_count": 0,
                "fraud_rate": None
            }

        labels = clean["is_fraud"]

        if (
            labels.isna().any()
            or not labels.isin([0, 1]).all()
        ):

            raise ValueError(
                "Fraud labels must be binary and non-null"
            )

        amounts = clean["amount_cents"]

        if amounts.isna().any():

            raise ValueError(
                "Transaction amounts cannot be missing"
            )

        fraud_count = int(
            (labels == 1).sum()
        )

        return {
            "transaction_count": len(clean),

            "total_amount_cents": int(
                amounts.sum()
            ),

            "average_amount_cents": float(
                amounts.mean()
            ),

            "median_amount_cents": float(
                amounts.median()
            ),

            "fraud_count": fraud_count,

            "fraud_rate": (
                fraud_count / len(clean)
            )
        }

    @staticmethod
    def add_transaction_features(
        df: pd.DataFrame
    ) -> pd.DataFrame:

        result = df.copy()

        result["amount_dollars"] = (
            result["amount_cents"] / 100
        )

        result["is_high_value"] = (
            result["amount_cents"] >= 100000
        ).astype("int8")

        result["transaction_hour"] = (
            result["timestamp"].dt.hour
        )

        result["transaction_day"] = (
            result["timestamp"].dt.day_of_week
        )

        result["is_weekend"] = (
            result["transaction_day"] >= 5
        ).astype("int8")

        return result