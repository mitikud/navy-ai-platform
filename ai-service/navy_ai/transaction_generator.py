import csv
import json
from pathlib import Path

import numpy as np

from navy_ai.synthetic_data_models import (
    SyntheticDataConfig
)


class SyntheticBankingDataGenerator:

    def __init__(
        self,
        config: SyntheticDataConfig
    ) -> None:

        self.config = config

    def generate(
        self
    ) -> tuple[dict, dict]:

        # Create independent random streams
        seed_sequence = np.random.SeedSequence(
            self.config.seed
        )

        seeds = seed_sequence.spawn(3)

        customer_rng = np.random.default_rng(
            seeds[0]
        )

        transaction_rng = np.random.default_rng(
            seeds[1]
        )

        quality_rng = np.random.default_rng(
            seeds[2]
        )

        customers = self._generate_customers(
            customer_rng
        )

        transactions = self._generate_transactions(
            transaction_rng,
            customers
        )

        self._inject_customer_quality_issues(
            customers,
            quality_rng
        )

        transactions = (
            self._inject_transaction_quality_issues(
                transactions,
                quality_rng
            )
        )

        return customers, transactions

    def _generate_customers(
        self,
        rng: np.random.Generator
    ) -> dict:

        count = self.config.customer_count

        customer_ids = np.arange(
            1,
            count + 1,
            dtype=np.int64
        )

        ages = rng.integers(
            18,
            81,
            size=count,
            dtype=np.int16
        )

        incomes = rng.lognormal(
            mean=np.log(65000),
            sigma=0.45,
            size=count
        )

        incomes = np.round(
            np.clip(
                incomes,
                15000,
                500000
            ),
            2
        )

        credit_scores = rng.normal(
            loc=700,
            scale=60,
            size=count
        )

        credit_scores = np.rint(
            np.clip(
                credit_scores,
                300,
                850
            )
        ).astype(np.int16)

        account_types = rng.choice(
            ["CHECKING", "SAVINGS", "BOTH"],
            size=count,
            p=[0.50, 0.20, 0.30]
        )

        return {
            "customer_id": customer_ids,
            "age": ages,
            "annual_income": incomes,
            "credit_score": credit_scores,
            "account_type": account_types
        }

    def _generate_transactions(
        self,
        rng: np.random.Generator,
        customers: dict
    ) -> dict:

        count = self.config.transaction_count

        transaction_ids = np.arange(
            1,
            count + 1,
            dtype=np.int64
        )

        customer_ids = rng.choice(
            customers["customer_id"],
            size=count,
            replace=True
        )

        # Generate simulated ground-truth labels
        fraud_labels = rng.binomial(
            n=1,
            p=self.config.fraud_rate,
            size=count
        ).astype(np.int8)

        # Generate overlapping amount distributions
        normal_amounts = rng.lognormal(
            mean=4.5,
            sigma=1.0,
            size=count
        )

        fraud_amounts = rng.lognormal(
            mean=6.0,
            sigma=1.2,
            size=count
        )

        amounts = np.where(
            fraud_labels == 1,
            fraud_amounts,
            normal_amounts
        )

        amounts = np.clip(
            amounts,
            0.01,
            100000
        )

        # Store amounts as integer cents
        amount_cents = np.rint(
            amounts * 100
        ).astype(np.int64)

        transaction_types = rng.choice(
            ["PURCHASE", "TRANSFER", "ATM", "DEPOSIT"],
            size=count,
            p=[0.60, 0.20, 0.15, 0.05]
        )

        channels = rng.choice(
            ["MOBILE", "WEB", "BRANCH"],
            size=count,
            p=[0.60, 0.30, 0.10]
        )

        # Maintain a simple channel/type constraint
        channels = np.where(
            transaction_types == "ATM",
            "ATM",
            channels
        )

        # Fraud and normal records have different
        # but overlapping behavioral probabilities.
        foreign_probabilities = np.where(
            fraud_labels == 1,
            0.35,
            0.05
        )

        foreign_transactions = rng.binomial(
            n=1,
            p=foreign_probabilities
        ).astype(np.int8)

        device_probabilities = np.where(
            fraud_labels == 1,
            0.45,
            0.10
        )

        new_devices = rng.binomial(
            n=1,
            p=device_probabilities
        ).astype(np.int8)

        # Generate timestamps
        start = np.datetime64(
            self.config.start_date,
            "s"
        )

        days = (
            self.config.end_date
            - self.config.start_date
        ).days + 1

        total_seconds = days * 86400

        offsets = rng.integers(
            low=0,
            high=total_seconds,
            size=count
        )

        timestamps = start + offsets.astype(
            "timedelta64[s]"
        )

        return {
            "transaction_id": transaction_ids,
            "customer_id": customer_ids,
            "timestamp": timestamps,
            "amount_cents": amount_cents,
            "transaction_type": transaction_types,
            "channel": channels,
            "foreign_transaction": foreign_transactions,
            "new_device": new_devices,
            "is_fraud": fraud_labels
        }

    def _inject_customer_quality_issues(
        self,
        customers: dict,
        rng: np.random.Generator
    ) -> None:

        count = self.config.customer_count

        missing_count = int(
            count * self.config.missing_rate
        )

        if missing_count == 0:
            return

        indices = rng.choice(
            count,
            size=missing_count,
            replace=False
        )

        customers["annual_income"][indices] = np.nan

    def _inject_transaction_quality_issues(
        self,
        transactions: dict,
        rng: np.random.Generator
    ) -> dict:

        count = self.config.transaction_count

        # Inject large-amount anomalies
        anomaly_count = int(
            count * self.config.anomaly_rate
        )

        if anomaly_count > 0:

            indices = rng.choice(
                count,
                size=anomaly_count,
                replace=False
            )

            transactions["amount_cents"][indices] *= 10

        # Inject missing channel values
        missing_count = int(
            count * self.config.missing_rate
        )

        if missing_count > 0:

            indices = rng.choice(
                count,
                size=missing_count,
                replace=False
            )

            transactions["channel"][indices] = ""

        # Append complete duplicate records
        duplicate_count = int(
            count * self.config.duplicate_rate
        )

        if duplicate_count > 0:

            indices = rng.choice(
                count,
                size=duplicate_count,
                replace=False
            )

            transactions = {
                column: np.concatenate(
                    (values, values[indices])
                )
                for column, values
                in transactions.items()
            }

        return transactions

    @staticmethod
    def export_csv(
        dataset: dict,
        destination: Path
    ) -> None:

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        columns = list(dataset.keys())

        with destination.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow(columns)

            for row in zip(
                *dataset.values(),
                strict=True
            ):

                writer.writerow([
                    ""
                    if isinstance(value, (float, np.floating))
                    and np.isnan(value)
                    else value
                    for value in row
                ])

    def export(
        self,
        customers: dict,
        transactions: dict,
        output_directory: Path
    ) -> None:

        output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.export_csv(
            customers,
            output_directory / "customers.csv"
        )

        self.export_csv(
            transactions,
            output_directory / "transactions.csv"
        )

        metadata = {
            "generator_version": "1.0.0",
            "synthetic": True,
            "configuration": self.config.model_dump(
                mode="json"
            ),
            "customer_rows": int(
                customers["customer_id"].size
            ),
            "transaction_rows": int(
                transactions["transaction_id"].size
            ),
            "numpy_version": np.__version__
        }

        metadata_path = (
            output_directory / "metadata.json"
        )

        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8"
        )